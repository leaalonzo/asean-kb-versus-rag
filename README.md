# ASEAN KB vs RAG

Benchmarking two LLM pipeline architectures for ASEAN equity research:

1. **Traditional RAG** — chunk → embed → retrieve → generate
2. **Knowledge Base Synthesis** — inspired by Andrej Karpathy's approach: distil all source documents into a structured briefing document upfront, then use it as the system prompt for every question

20 CFA-style analyst questions. GPT-4o throughout. All public data.

---

## Results

| | RAG | KB | Delta |
|---|---|---|---|
| **Overall avg score (1–5)** | **4.09** | **4.50** | **+0.41** |
| Completeness | 4.20 | 4.50 | +0.30 |
| Reasoning Depth | 4.20 | 4.50 | +0.30 |
| CFA Alignment | 4.20 | 4.55 | +0.35 |
| Factual Grounding | 3.75 | 4.45 | **+0.70** |

**Win/Loss across 20 questions: KB 10 — RAG 5 — Ties 5**

### By category

| Category | RAG | KB | Delta |
|---|---|---|---|
| Macro | 4.15 | 5.00 | **+0.85** |
| Comparative | 3.65 | 4.40 | **+0.75** |
| Risk | 4.10 | 4.15 | +0.05 |
| Equity Valuation | 4.45 | 4.45 | 0.00 |

### Cost & latency (20 questions)

| | Approx cost | Avg latency |
|---|---|---|
| RAG | $0.39 | 12s |
| KB | $0.91 | 25s |

KB costs ~2.4× more per query because the full 14,386-token knowledge base is included in every system prompt. The upfront KB synthesis cost (~$3–5) amortises across all subsequent queries.

### Key findings

- **KB dominates synthesis questions.** Macro and comparative questions that require reasoning across multiple source documents strongly favour KB. RAG retrieves accurate fragments but misses the cross-document connections.
- **RAG holds its own on precise retrieval.** When the answer lives in a specific table (e.g. AMRO GDP comparison tables for Vietnam and Indonesia), RAG's targeted chunk retrieval outperforms KB's compressed synthesis.
- **RAG's failure mode is incompleteness, not hallucination.** RAG answers are accurate but narrower — they answer the question that was asked of the retrieved chunks, not of the full document set.
- **Factual grounding is the biggest dimension gap (+0.70).** The synthesis step contextualises every fact alongside related facts; RAG chunks sometimes surface the right number without the surrounding context.

---

## Pipelines

### RAG Pipeline
Raw PDFs → pdfplumber extraction → cleaned text → 1,024-token overlapping chunks (205-token overlap) → `text-embedding-3-small` embeddings → ChromaDB (cosine similarity) → top-5 retrieval at query time → GPT-4o generation.

### KB Synthesis Pipeline
Raw PDFs → per-document fact extraction (GPT-4o, chunked for large docs) → structured facts cached to disk → single merge call into 10-section KB (~14k tokens) → KB used as system prompt for every query → GPT-4o generation. No retrieval step.

---

## Data Sources

All publicly available:

| Source | Documents |
|--------|-----------|
| **BSP** (bsp.gov.ph) | Monetary Policy Summaries — Nov 2023, May 2024, Dec 2024 |
| **AMRO** (amro-asia.org) | Regional Economic Outlook — 2023, 2024 |
| **PSE Edge** (edge.pse.com.ph) | BDO Unibank 2025 Annual Report |
| | SM Prime Holdings 2025 Annual Report |
| | Ayala Corporation 2025 Integrated Report |

---

## Stack

| Component | Choice |
|-----------|--------|
| LLM | `gpt-4o-2024-11-20` |
| Embeddings | `text-embedding-3-small` |
| Vector store | ChromaDB (persistent, local) |
| PDF parsing | pdfplumber |
| Tokenisation | tiktoken |
| Data | pandas |

No LangChain. No LlamaIndex. Plain Python only.

---

## Repo Structure

```
asean-kb-vs-rag/
├── data/
│   ├── raw/                    # Source PDFs — not tracked; download from sources in table above
│   ├── processed/              # Cleaned plain-text files
│   └── knowledge_base/
│       ├── asean_equity_kb.txt # Synthesised KB (14,386 tokens)
│       └── facts/              # Per-document extracted facts (cache)
├── src/
│   ├── data/
│   │   ├── fetcher.py          # PDF text extraction (pdfplumber)
│   │   └── preprocessor.py     # Header/footer cleaning, whitespace normalisation
│   ├── rag/
│   │   ├── embedder.py         # text-embedding-3-small, batched + retry
│   │   ├── vectorstore.py      # ChromaDB ingest + query
│   │   └── pipeline.py         # rag_query() → {answer, sources, usage}
│   ├── kb/
│   │   ├── synthesizer.py      # Multi-step KB synthesis with TPM rate limiting
│   │   └── pipeline.py         # kb_query() → {answer, usage}
│   └── eval/
│       ├── evaluator.py        # Run all questions, save raw_responses.json
│       └── scorer.py           # GPT-4o-as-judge → scores.json + comparison_results.csv
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_rag_pipeline.ipynb
│   ├── 03_kb_synthesis.ipynb
│   └── 04_evaluation.ipynb
├── questions/
│   └── cfa_analyst_questions.json  # 20 CFA-style evaluation questions
└── results/
    ├── comparison_results.csv      # Full results with scores, costs, latency
    ├── raw_responses.json          # All 20 question × 2 pipeline answers
    ├── scores.json                 # GPT-4o judge scores
    ├── score_distribution.png
    ├── score_by_category.png
    └── score_by_dimension.png
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

Run notebooks in order: `01` → `02` → `03` → `04`.

**Note on API limits:** Built on an OpenAI Tier 1 account (30k TPM). The KB synthesis step includes a sliding-window rate limiter. Full extraction takes ~40–60 min on Tier 1. Facts are cached to disk so the merge can be re-run without re-extraction.

---

## Disclaimer

Personal project using publicly available data only. Views are my own and do not represent my employer.
