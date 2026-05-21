from openai import OpenAI
from src.rag import vectorstore

MODEL = "gpt-4o-2024-11-20"

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

_SYSTEM_PROMPT = (
    "You are a CFA-trained equity research analyst specialising in ASEAN markets, "
    "particularly the Philippines. Answer questions using only the provided source excerpts. "
    "Be precise, cite specific data points, and structure your reasoning as a professional "
    "analyst would. If the excerpts do not contain sufficient information to answer fully, "
    "say so explicitly rather than speculating."
)


def _build_prompt(question: str, chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        label = f"[{i}] {meta.get('source', '').upper()} — {meta.get('doc_type', '')} ({meta.get('date', '')})"
        if meta.get("company"):
            label += f" — {meta['company']}"
        parts.append(f"{label}\n{chunk['text']}")

    context = "\n\n---\n\n".join(parts)
    return f"SOURCE EXCERPTS:\n\n{context}\n\nQUESTION: {question}"


def rag_query(question: str, k: int = 5) -> dict:
    chunks = vectorstore.query(question, n_results=k)
    prompt = _build_prompt(question, chunks)

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": chunks,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }
