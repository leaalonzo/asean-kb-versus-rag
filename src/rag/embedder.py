import time

from openai import OpenAI, RateLimitError, APIError

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100
MAX_RETRIES = 3

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def embed_texts(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """Embed texts using text-embedding-3-small with batching and exponential-backoff retry."""
    all_embeddings: list[list[float]] = []

    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start : batch_start + batch_size]

        for attempt in range(MAX_RETRIES):
            try:
                response = _get_client().embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=batch,
                )
                all_embeddings.extend(item.embedding for item in response.data)
                break
            except RateLimitError:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = 2 ** attempt
                print(f"Rate limit hit — retrying in {wait}s (attempt {attempt + 1})")
                time.sleep(wait)
            except APIError as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                wait = 2 ** attempt
                print(f"API error: {e} — retrying in {wait}s")
                time.sleep(wait)

    return all_embeddings
