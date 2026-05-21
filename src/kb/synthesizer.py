import re
import time
from collections import deque
from pathlib import Path

import tiktoken
from openai import OpenAI, RateLimitError

MODEL = "gpt-4o-2024-11-20"
EXTRACT_CHUNK_TOKENS = 20_000  # keeps each extraction request under Tier-1 30k TPM limit

# Per-doc fact truncation before merge:
# 8 docs × 2000 tokens = 16k facts + ~1.5k overhead = ~17.5k input
# merge max_tokens = 12_000 → total ~29.5k < 30k per-request limit
MAX_FACT_TOKENS_PER_DOC = 2_000
MERGE_MAX_TOKENS = 12_000

# Intermediate facts saved here so re-running merge doesn't re-extract everything
FACTS_DIR = Path(__file__).parent.parent.parent / "data" / "knowledge_base" / "facts"

# Sliding-window TPM rate limiter
_TPM_LIMIT = 26_000
_window_times: deque[float] = deque()
_window_tokens: deque[int] = deque()

_enc = tiktoken.get_encoding("cl100k_base")
_client: OpenAI | None = None

KB_TEMPLATE = """\
# ASEAN Equity Research Knowledge Base
## Sources: BSP Monetary Policy Reports | AMRO Regional Economic Outlook | PSE Annual Reports (BDO, SM Prime, Ayala)

---

## 1. Philippine & ASEAN Macro Environment
[GDP growth, inflation, current account, fiscal position, FX, regional growth context]

## 2. Monetary Policy & Rate Outlook
[BSP policy rate decisions, rate path expectations, inflation targeting, divergence from Fed]

## 3. Banking Sector Outlook
[NIM trends, loan growth, asset quality, capital adequacy, sector tailwinds and risks]

## 4. Real Estate / Property Sector Outlook
[Residential and commercial property trends, office vacancy, retail performance, affordability]

## 5. Conglomerates Sector Outlook
[Holding company structures, NAV dynamics, subsidiary performance, discount-to-NAV trends]

## 6. Company Profile: BDO Unibank
[Key financials, ROE, ROA, NIM, NPL ratio, capital ratios, strategic priorities, risks]

## 7. Company Profile: SM Prime Holdings
[Key financials, rental revenues, REIT exposure, development pipeline, strategy, risks]

## 8. Company Profile: Ayala Corporation
[Key financials, NAV by subsidiary, dividend policy, capital allocation, strategy, risks]

## 9. CFA Framework Applications
[Applicable valuation methods: DDM, P/B, NAV discount; key assumptions; peer benchmarks]

## 10. Key Risk Factors
[Macro risks, sector risks, company-specific risks, ESG considerations, tail scenarios]
"""

_EXTRACT_SYSTEM = (
    "You are a CFA-trained research analyst extracting structured facts from a financial document. "
    "Extract ONLY factual, specific, quantitative information relevant to equity analysis. "
    "Include: key metrics (GDP, rates, ROE, NPL, NIM, revenues, margins, etc.), policy decisions, "
    "sector trends, company financials, risks, and forward guidance. "
    "Preserve exact numbers and dates. Use bullet points grouped by topic. "
    "Skip boilerplate, legal disclaimers, table-of-contents text, and administrative content. "
    "For AMRO reports: prioritise Philippines-specific data and ASEAN regional macro context."
)

_CONSOLIDATE_SYSTEM = (
    "You are a CFA-trained research analyst. "
    "Below are fact extracts from sequential sections of the same document. "
    "Consolidate them into a single, deduplicated, well-organised fact set. "
    "Preserve all specific numbers and dates. Remove duplicates. Group by topic."
)

_MERGE_SYSTEM = (
    "You are a senior CFA-trained equity research analyst writing sections of a structured "
    "knowledge base on Philippine and ASEAN equities. Rules:\n"
    "- Use ONLY information present in the provided source facts\n"
    "- Preserve specific numbers, dates, and metrics exactly as given\n"
    "- Write in analytical prose; use bullet points for data-heavy lists\n"
    "- Cross-reference across sources where relevant (e.g. BSP rates → BDO NIM impact)\n"
    "- If a section has insufficient source data, write one sentence noting the gap\n"
    "- Write every section to its FULL stated token target — do not abbreviate\n"
    "- Do NOT speculate or add information not present in the source facts"
)

# Two groups of sections — one API call per group.
# Each call: ~12k input + 6k output = ~18k tokens, well under the 30k per-request limit.
_SECTION_GROUPS = [
    {
        "label": "Part 1 — Macro & Sectors (sections 1–5)",
        "sections": (
            "## 1. Philippine & ASEAN Macro Environment\n"
            "Cover: GDP growth trajectory, inflation path, current account, fiscal deficit & debt-to-GDP, "
            "FX dynamics, gross international reserves, labour market. ASEAN regional context. Target: 1,500 tokens.\n\n"
            "## 2. Monetary Policy & Rate Outlook\n"
            "Cover: BSP policy rate decisions with dates and bps, inflation targeting framework, "
            "rate path expectations, divergence from Fed policy, implications for equities. Target: 1,200 tokens.\n\n"
            "## 3. Banking Sector Outlook\n"
            "Cover: NIM trends, loan growth, asset quality (NPL ratios), capital adequacy, "
            "sector-level tailwinds and headwinds, rate sensitivity. Target: 1,000 tokens.\n\n"
            "## 4. Real Estate / Property Sector Outlook\n"
            "Cover: residential demand, commercial/office vacancy, retail performance, "
            "affordability metrics, pipeline, REIT dynamics. Target: 800 tokens.\n\n"
            "## 5. Conglomerates Sector Outlook\n"
            "Cover: holding company structures, NAV composition, discount-to-NAV dynamics, "
            "cross-subsidiary dependencies, capital allocation trends. Target: 800 tokens."
        ),
        "max_tokens": 6_000,
    },
    {
        "label": "Part 2 — Companies, CFA & Risks (sections 6–10)",
        "sections": (
            "## 6. Company Profile: BDO Unibank\n"
            "Cover: key financials (revenue, net income, ROE, ROA, NIM, NPL ratio, CAR), "
            "strategic priorities, competitive positioning, key risks. Target: 1,200 tokens.\n\n"
            "## 7. Company Profile: SM Prime Holdings\n"
            "Cover: key financials (rental revenues, net income, margins, REIT exposure), "
            "development pipeline, geographic mix, strategy, key risks. Target: 1,200 tokens.\n\n"
            "## 8. Company Profile: Ayala Corporation\n"
            "Cover: NAV breakdown by subsidiary, key financials, dividend policy, "
            "capital allocation, strategic priorities, key risks. Target: 1,200 tokens.\n\n"
            "## 9. CFA Framework Applications\n"
            "Cover: appropriate valuation methods for each company (DDM for BDO, P/B for banks, "
            "NAV discount for Ayala), key assumptions, sensitivity drivers, peer benchmarks. Target: 1,500 tokens.\n\n"
            "## 10. Key Risk Factors\n"
            "Cover: macro risks, monetary policy risks, sector-specific risks, "
            "company-specific risks, ESG considerations, tail scenarios. Target: 1,000 tokens."
        ),
        "max_tokens": 6_500,
    },
]

_KB_HEADER = (
    "# ASEAN Equity Research Knowledge Base\n"
    "## Sources: BSP Monetary Policy Reports | AMRO Regional Economic Outlook "
    "| PSE Annual Reports (BDO, SM Prime, Ayala)\n\n---"
)


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _token_count(text: str) -> int:
    return len(_enc.encode(text))


def _tpm_guard(input_tokens: int, output_estimate: int = 2_000) -> None:
    """Block until we have headroom in the current 60-second TPM window."""
    needed = input_tokens + output_estimate
    while True:
        now = time.time()
        while _window_times and now - _window_times[0] >= 60:
            _window_times.popleft()
            _window_tokens.popleft()
        used = sum(_window_tokens)
        if used + needed <= _TPM_LIMIT or not _window_times:
            # Proceed if we have headroom, or if the window is empty and the request
            # itself exceeds our conservative limit (we let OpenAI enforce the hard cap).
            _window_times.append(now)
            _window_tokens.append(needed)
            return
        wait = 61 - (now - _window_times[0])
        print(f"\n    [rate limit] {used:,} tokens in window — waiting {wait:.0f}s…", end="", flush=True)
        time.sleep(max(wait, 1))


def _chat(
    system: str,
    user: str,
    max_tokens: int | None = None,
    max_retries: int = 3,
) -> str:
    input_tokens = _token_count(system) + _token_count(user)
    output_estimate = max_tokens if max_tokens is not None else 2_000
    _tpm_guard(input_tokens, output_estimate)

    for attempt in range(max_retries):
        try:
            kwargs: dict = dict(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.3,
            )
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

            resp = _get_client().chat.completions.create(**kwargs)
            if resp.choices[0].finish_reason == "length":
                print("\n  ⚠  Output was truncated (finish_reason=length). Input may still be too large.")
            return resp.choices[0].message.content
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            wait = 60 * (attempt + 1)
            print(f"\n    [RateLimitError] retrying in {wait}s…", end="", flush=True)
            time.sleep(wait)


def _split(text: str, max_tokens: int | None = None) -> list[str]:
    chunk_size = max_tokens if max_tokens is not None else EXTRACT_CHUNK_TOKENS
    tokens = _enc.encode(text)
    return [
        _enc.decode(tokens[i : i + chunk_size])
        for i in range(0, len(tokens), chunk_size)
    ]


def _label_to_filename(label: str) -> str:
    return re.sub(r"[^\w\-]", "_", label) + ".txt"


def save_facts(facts: list[str], labels: list[str]) -> None:
    """Persist per-document fact extracts so merge can be re-run without re-extraction."""
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    for fact, label in zip(facts, labels):
        (FACTS_DIR / _label_to_filename(label)).write_text(fact, encoding="utf-8")


def load_facts(labels: list[str]) -> list[str] | None:
    """Load saved facts if all exist; returns None if any file is missing."""
    facts = []
    for label in labels:
        path = FACTS_DIR / _label_to_filename(label)
        if not path.exists():
            return None
        facts.append(path.read_text(encoding="utf-8"))
    return facts


def extract_facts(doc_text: str, source_label: str) -> str:
    """Extract structured analyst-relevant facts from one document, chunking if needed."""
    chunks = _split(doc_text)

    if len(chunks) == 1:
        return _chat(_EXTRACT_SYSTEM, f"Document: {source_label}\n\n{chunks[0]}")

    print(f"    → {len(chunks)} chunks", end="", flush=True)
    chunk_facts = []
    for i, chunk in enumerate(chunks):
        chunk_facts.append(
            _chat(_EXTRACT_SYSTEM, f"Document: {source_label} (part {i+1}/{len(chunks)})\n\n{chunk}")
        )
        print(".", end="", flush=True)

    combined = "\n\n---\n\n".join(
        f"[Part {i+1}]\n{f}" for i, f in enumerate(chunk_facts)
    )
    result = _chat(_CONSOLIDATE_SYSTEM, f"Document: {source_label}\n\n{combined}")
    print(" consolidated")
    return result


def merge_to_knowledge_base(
    facts: list[str],
    labels: list[str],
    structure: str = KB_TEMPLATE,
) -> str:
    """
    Merge all per-document fact extracts into one structured KB document.

    Uses two API calls (sections 1–5, then 6–10) so each call stays well within
    the Tier-1 30k per-request TPM limit while still hitting the 12k token target.
    """
    # Truncate each fact extract to keep merge input manageable
    truncated = []
    for label, fact in zip(labels, facts):
        tokens = _enc.encode(fact)
        if len(tokens) > MAX_FACT_TOKENS_PER_DOC:
            print(f"  Truncating {label}: {len(tokens):,} → {MAX_FACT_TOKENS_PER_DOC:,} tokens")
            truncated.append(_enc.decode(tokens[:MAX_FACT_TOKENS_PER_DOC]))
        else:
            truncated.append(fact)

    facts_block = ("\n\n" + "=" * 60 + "\n\n").join(
        f"SOURCE: {label}\n\n{fact}" for label, fact in zip(labels, truncated)
    )

    kb_parts = [_KB_HEADER]

    for group in _SECTION_GROUPS:
        user = (
            f"SOURCE FACTS:\n\n{facts_block}\n\n"
            f"Write ONLY the following KB sections. "
            f"Aim for each section's stated token target.\n\n"
            f"{group['sections']}"
        )
        input_toks = _token_count(_MERGE_SYSTEM) + _token_count(user)
        print(
            f"\n  {group['label']}: {input_toks:,} input tokens | "
            f"max_tokens={group['max_tokens']:,}"
        )

        # Clear window and wait so this call gets the full 30k TPM budget
        _window_times.clear()
        _window_tokens.clear()
        print("  Waiting 65s for TPM window to reset…", end="", flush=True)
        time.sleep(65)
        print(" done")

        part = _chat(_MERGE_SYSTEM, user, max_tokens=group["max_tokens"])
        part_toks = _token_count(part)
        print(f"  → {part_toks:,} tokens written")
        kb_parts.append(part)

    return "\n\n".join(kb_parts)


_SECTION_TARGETS = [
    ("## 1. Philippine & ASEAN Macro Environment", 1_500),
    ("## 2. Monetary Policy & Rate Outlook",        1_200),
    ("## 3. Banking Sector Outlook",                1_000),
    ("## 4. Real Estate / Property Sector Outlook",   800),
    ("## 5. Conglomerates Sector Outlook",             800),
    ("## 6. Company Profile: BDO Unibank",           1_200),
    ("## 7. Company Profile: SM Prime Holdings",     1_200),
    ("## 8. Company Profile: Ayala Corporation",     1_200),
    ("## 9. CFA Framework Applications",             1_500),
    ("## 10. Key Risk Factors",                      1_000),
]

_SECTION_SYSTEM = (
    "You are a senior CFA-trained equity research analyst writing one section of a "
    "knowledge base on Philippine and ASEAN equities. "
    "You will be given the current draft of this section and source facts. "
    "Write an expanded, analyst-quality version of the section. Include:\n"
    "- All specific numbers and dates from the source facts\n"
    "- Analytical implications for equity investors\n"
    "- CFA framework context (valuation multiples, risk factors, return drivers)\n"
    "- Cross-references to other parts of the picture (e.g. macro → sector → company)\n"
    "Use analytical prose for narrative; bullet points for data-heavy lists. "
    "Write the FULL section — do not stop early. "
    "Output ONLY the section body (no header line)."
)


def expand_kb(current_kb: str, facts: list[str], labels: list[str]) -> str:
    """
    Expand a short KB section-by-section (one API call per section).
    Each call is ~13k tokens — fits 2 per minute under the Tier-1 30k TPM limit.
    The rate limiter handles pacing automatically after an initial 65s window clear.
    """
    import re

    facts_block = ("\n\n" + "=" * 60 + "\n\n").join(
        f"SOURCE: {label}\n\n{fact}" for label, fact in zip(labels, facts)
    )

    # Parse current KB into {header: body}
    raw_sections = re.split(r"(?=^## )", current_kb, flags=re.MULTILINE)
    section_map: dict[str, str] = {}
    for s in raw_sections:
        if not s.strip():
            continue
        lines = s.strip().splitlines()
        section_map[lines[0].strip()] = "\n".join(lines[1:]).strip()

    # Clear window once at the start so the first call gets a clean budget
    _window_times.clear()
    _window_tokens.clear()
    print("  Waiting 65s for TPM window to reset before section expansion...", end="", flush=True)
    time.sleep(65)
    print(" done\n")

    header_block = (
        "# ASEAN Equity Research Knowledge Base\n"
        "## Sources: BSP Monetary Policy Reports | AMRO Regional Economic Outlook "
        "| PSE Annual Reports (BDO, SM Prime, Ayala)\n\n---"
    )
    expanded_sections = [header_block]

    for i, (section_header, target_tokens) in enumerate(_SECTION_TARGETS, 1):
        draft = section_map.get(section_header, "(no draft available)")
        user = (
            f"SECTION: {section_header}\n"
            f"TARGET LENGTH: {target_tokens} tokens\n\n"
            f"CURRENT DRAFT:\n{draft}\n\n"
            f"SOURCE FACTS:\n{facts_block}"
        )
        input_toks = _token_count(_SECTION_SYSTEM) + _token_count(user)
        print(
            f"  [{i}/{len(_SECTION_TARGETS)}] {section_header}  "
            f"({input_toks:,} input, max {target_tokens + 300} output)",
            end=" ", flush=True,
        )
        section_body = _chat(_SECTION_SYSTEM, user, max_tokens=target_tokens + 300)
        written = _token_count(section_body)
        print(f"→ {written:,} tokens")
        expanded_sections.append(f"{section_header}\n\n{section_body}")

    return "\n\n---\n\n".join(expanded_sections)


def synthesize_to_kb(documents: list[str], labels: list[str]) -> str:
    """
    Two-step KB synthesis (Karpathy approach):
      Step 1 — extract structured facts per document (loads from disk if already saved)
      Step 2 — merge into one structured KB document
    """
    # Step 1: extract (or load from cache)
    facts = load_facts(labels)
    if facts is not None:
        print(f"Step 1: Loaded {len(facts)} saved fact extracts from {FACTS_DIR}")
    else:
        print(f"Step 1: Extracting facts from {len(documents)} documents…")
        facts = []
        for i, (doc, label) in enumerate(zip(documents, labels), 1):
            tok = _token_count(doc)
            print(f"  [{i}/{len(documents)}] {label}  ({tok:,} tokens)", end=" ", flush=True)
            fact = extract_facts(doc, label)
            facts.append(fact)
            print(f"  → {_token_count(fact):,} fact tokens")
        save_facts(facts, labels)
        print(f"  Facts saved to {FACTS_DIR}")

    # Step 2: merge
    print("\nStep 2: Merging into structured knowledge base…", flush=True)
    return merge_to_knowledge_base(facts, labels)
