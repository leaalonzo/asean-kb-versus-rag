"""
Run all 20 CFA questions through both RAG and KB pipelines.
Saves raw responses to results/raw_responses.json (resume-safe).
"""

import json
import time
from pathlib import Path

QUESTIONS_PATH = Path(__file__).parent.parent.parent / "questions" / "cfa_analyst_questions.json"
RESULTS_DIR    = Path(__file__).parent.parent.parent / "results"
RAW_PATH       = RESULTS_DIR / "raw_responses.json"


def _load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def _load_existing(path: Path) -> dict[int, dict]:
    """Return dict keyed by question id for resume support."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["id"]: r for r in data}


def _save(records: dict[int, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(list(records.values()), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_evaluation(
    kb_text: str | None = None,
    resume: bool = True,
    pause_between: float = 5.0,
) -> list[dict]:
    """
    Run both pipelines on all 20 questions.

    Args:
        kb_text:        Pre-loaded KB string (loads from disk if None).
        resume:         Skip questions already in raw_responses.json.
        pause_between:  Seconds to wait between questions (TPM headroom).

    Returns:
        List of result records, one per question.
    """
    from src.rag.pipeline import rag_query
    from src.kb.pipeline  import kb_query

    questions = _load_questions()
    existing  = _load_existing(RAW_PATH) if resume else {}

    total     = len(questions)
    skipped   = 0

    for i, q in enumerate(questions, 1):
        qid = q["id"]

        if resume and qid in existing:
            print(f"[{i:2d}/{total}] skip  Q{qid:02d}  (already done)")
            skipped += 1
            continue

        print(f"[{i:2d}/{total}] RAG   Q{qid:02d}  {q['question'][:60]}...")
        t0 = time.perf_counter()
        rag_result = rag_query(q["question"])
        rag_elapsed = time.perf_counter() - t0

        print(f"        KB    Q{qid:02d}")
        t0 = time.perf_counter()
        kb_result = kb_query(q["question"], kb_text=kb_text)
        kb_elapsed = time.perf_counter() - t0

        record = {
            "id":       qid,
            "category": q["category"],
            "question": q["question"],
            "rag": {
                "answer":        rag_result["answer"],
                "latency_s":     round(rag_elapsed, 2),
                "prompt_tokens": rag_result["usage"]["prompt_tokens"],
                "completion_tokens": rag_result["usage"]["completion_tokens"],
                "total_tokens":  rag_result["usage"]["total_tokens"],
                "sources": [
                    {
                        "source":   c.get("metadata", {}).get("source", ""),
                        "doc_type": c.get("metadata", {}).get("doc_type", ""),
                        "distance": c.get("distance"),
                    }
                    for c in rag_result.get("sources", [])
                ],
            },
            "kb": {
                "answer":            kb_result["answer"],
                "latency_s":         round(kb_elapsed, 2),
                "prompt_tokens":     kb_result["usage"]["prompt_tokens"],
                "completion_tokens": kb_result["usage"]["completion_tokens"],
                "total_tokens":      kb_result["usage"]["total_tokens"],
            },
        }

        existing[qid] = record
        _save(existing, RAW_PATH)
        print(f"        saved  RAG {rag_result['usage']['total_tokens']}t  "
              f"KB {kb_result['usage']['total_tokens']}t  "
              f"({rag_elapsed:.1f}s / {kb_elapsed:.1f}s)")

        if i < total:
            time.sleep(pause_between)

    print(f"\nDone — {total - skipped} new, {skipped} skipped.  "
          f"Results at {RAW_PATH}")
    return list(existing.values())


def load_raw() -> list[dict]:
    """Load saved raw responses from disk."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"No raw responses found at {RAW_PATH}. Run run_evaluation() first.")
    return json.loads(RAW_PATH.read_text(encoding="utf-8"))
