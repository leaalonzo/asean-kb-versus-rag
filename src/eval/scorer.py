"""
GPT-4o-as-judge scoring for RAG vs KB responses.
Scores each response pair on 4 dimensions, 1–5 each.
Saves results/comparison_results.csv.
"""

import csv
import json
import time
from pathlib import Path

from openai import OpenAI

MODEL      = "gpt-4o-2024-11-20"
RESULTS_DIR = Path(__file__).parent.parent.parent / "results"
SCORES_PATH = RESULTS_DIR / "scores.json"
CSV_PATH    = RESULTS_DIR / "comparison_results.csv"

DIMENSIONS = ["completeness", "reasoning_depth", "cfa_alignment", "factual_grounding"]

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


_JUDGE_SYSTEM = """\
You are an expert CFA-trained evaluator assessing the quality of LLM answers \
to equity research questions about ASEAN markets.

Score each answer independently on four dimensions, each from 1 to 5:

- completeness (1–5): Does the answer address all parts of the question? \
  Does it cover the breadth of relevant factors?
- reasoning_depth (1–5): Does the answer demonstrate multi-step analytical \
  reasoning, not just surface-level recall? Does it connect facts to conclusions?
- cfa_alignment (1–5): Does the answer apply CFA-standard frameworks and \
  terminology correctly (DDM, DuPont, risk factors, valuation multiples, etc.)?
- factual_grounding (1–5): Are specific data points, numbers, company names, \
  and dates cited accurately and in context?

Return ONLY valid JSON in exactly this format — no explanation, no markdown:
{
  "rag": {
    "completeness": <int>,
    "reasoning_depth": <int>,
    "cfa_alignment": <int>,
    "factual_grounding": <int>,
    "rationale": "<one sentence>"
  },
  "kb": {
    "completeness": <int>,
    "reasoning_depth": <int>,
    "cfa_alignment": <int>,
    "factual_grounding": <int>,
    "rationale": "<one sentence>"
  }
}"""


def _judge_prompt(question: str, rag_answer: str, kb_answer: str) -> str:
    return (
        f"QUESTION:\n{question}\n\n"
        f"ANSWER A (RAG pipeline):\n{rag_answer}\n\n"
        f"ANSWER B (KB pipeline):\n{kb_answer}"
    )


def score_pair(question: str, rag_answer: str, kb_answer: str) -> dict:
    """Score one RAG/KB answer pair. Returns parsed JSON dict."""
    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user",   "content": _judge_prompt(question, rag_answer, kb_answer)},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def score_all(
    raw_records: list[dict],
    resume: bool = True,
    pause_between: float = 3.0,
) -> list[dict]:
    """
    Score all question pairs. Saves incrementally to scores.json.

    Args:
        raw_records:    Output of evaluator.load_raw().
        resume:         Skip questions already scored.
        pause_between:  Seconds between judge calls.

    Returns:
        List of score records.
    """
    existing: dict[int, dict] = {}
    if resume and SCORES_PATH.exists():
        for rec in json.loads(SCORES_PATH.read_text(encoding="utf-8")):
            existing[rec["id"]] = rec

    total = len(raw_records)
    skipped = 0

    for i, rec in enumerate(raw_records, 1):
        qid = rec["id"]

        if resume and qid in existing:
            print(f"[{i:2d}/{total}] skip Q{qid:02d}")
            skipped += 1
            continue

        print(f"[{i:2d}/{total}] scoring Q{qid:02d}  {rec['question'][:55]}...")
        scores = score_pair(rec["question"], rec["rag"]["answer"], rec["kb"]["answer"])

        score_record = {
            "id":       qid,
            "category": rec["category"],
            "question": rec["question"],
            "rag_scores":  scores.get("rag", {}),
            "kb_scores":   scores.get("kb", {}),
        }
        existing[qid] = score_record
        SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
        SCORES_PATH.write_text(
            json.dumps(list(existing.values()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"        RAG avg {_avg(scores.get('rag', {})):.2f}  "
              f"KB avg {_avg(scores.get('kb', {})):.2f}")

        if i < total:
            time.sleep(pause_between)

    print(f"\nScoring done — {total - skipped} new, {skipped} skipped.")
    return list(existing.values())


def _avg(scores: dict) -> float:
    vals = [v for k, v in scores.items() if k in DIMENSIONS]
    return sum(vals) / len(vals) if vals else 0.0


def to_csv(
    raw_records: list[dict],
    score_records: list[dict],
    path: Path | None = None,
) -> Path:
    """
    Merge raw responses + scores into comparison_results.csv.
    Returns path to the written file.
    """
    out_path = Path(path) if path else CSV_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_by_id   = {r["id"]: r for r in raw_records}
    score_by_id = {r["id"]: r for r in score_records}

    fieldnames = [
        "id", "category", "question",
        # RAG metrics
        "rag_completeness", "rag_reasoning_depth", "rag_cfa_alignment", "rag_factual_grounding",
        "rag_avg_score", "rag_rationale",
        "rag_latency_s", "rag_total_tokens",
        # KB metrics
        "kb_completeness", "kb_reasoning_depth", "kb_cfa_alignment", "kb_factual_grounding",
        "kb_avg_score", "kb_rationale",
        "kb_latency_s", "kb_total_tokens",
        # Delta
        "score_delta",   # kb_avg - rag_avg (positive = KB wins)
    ]

    rows = []
    for qid in sorted(set(raw_by_id) & set(score_by_id)):
        raw   = raw_by_id[qid]
        score = score_by_id[qid]

        rag_s = score.get("rag_scores", {})
        kb_s  = score.get("kb_scores",  {})
        rag_avg = _avg(rag_s)
        kb_avg  = _avg(kb_s)

        rows.append({
            "id":       qid,
            "category": raw["category"],
            "question": raw["question"],
            "rag_completeness":      rag_s.get("completeness", ""),
            "rag_reasoning_depth":   rag_s.get("reasoning_depth", ""),
            "rag_cfa_alignment":     rag_s.get("cfa_alignment", ""),
            "rag_factual_grounding": rag_s.get("factual_grounding", ""),
            "rag_avg_score":         round(rag_avg, 2),
            "rag_rationale":         rag_s.get("rationale", ""),
            "rag_latency_s":         raw["rag"]["latency_s"],
            "rag_total_tokens":      raw["rag"]["total_tokens"],
            "kb_completeness":       kb_s.get("completeness", ""),
            "kb_reasoning_depth":    kb_s.get("reasoning_depth", ""),
            "kb_cfa_alignment":      kb_s.get("cfa_alignment", ""),
            "kb_factual_grounding":  kb_s.get("factual_grounding", ""),
            "kb_avg_score":          round(kb_avg, 2),
            "kb_rationale":          kb_s.get("rationale", ""),
            "kb_latency_s":          raw["kb"]["latency_s"],
            "kb_total_tokens":       raw["kb"]["total_tokens"],
            "score_delta":           round(kb_avg - rag_avg, 2),
        })

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows → {out_path}")
    return out_path


def load_scores() -> list[dict]:
    """Load saved score records from disk."""
    if not SCORES_PATH.exists():
        raise FileNotFoundError(f"No scores found at {SCORES_PATH}. Run score_all() first.")
    return json.loads(SCORES_PATH.read_text(encoding="utf-8"))
