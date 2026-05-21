from openai import OpenAI
from pathlib import Path

MODEL = "gpt-4o-2024-11-20"
KB_PATH = Path(__file__).parent.parent.parent / "data" / "knowledge_base" / "asean_equity_kb.txt"

_client: OpenAI | None = None
_kb_cache: str | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def load_kb(kb_path: str | Path | None = None) -> str:
    """Load the KB from disk (cached in memory after first load)."""
    global _kb_cache
    if _kb_cache is None:
        path = Path(kb_path) if kb_path else KB_PATH
        _kb_cache = path.read_text(encoding="utf-8")
    return _kb_cache


def kb_query(question: str, kb_text: str | None = None) -> dict:
    """
    Query GPT-4o with the full KB as the system prompt.
    The KB is the analyst's complete briefing document — no retrieval step needed.
    """
    kb = kb_text if kb_text is not None else load_kb()

    system_prompt = (
        "You are a CFA-trained equity research analyst covering ASEAN markets. "
        "The following is your complete knowledge base on Philippine and ASEAN equities. "
        "Answer questions using ONLY the information in this knowledge base. "
        "Be precise, cite specific data points, and reason like a professional analyst. "
        "If information is not available in the knowledge base, say so explicitly rather than speculating."
        f"\n\nKNOWLEDGE BASE:\n\n{kb}"
    )

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )

    return {
        "answer": response.choices[0].message.content,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }
