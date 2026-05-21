import re
import hashlib
from pathlib import Path

import chromadb
import tiktoken

from src.rag.embedder import embed_texts

CHROMA_PATH = Path(__file__).parent.parent.parent / "data" / "chromadb"
COLLECTION_NAME = "asean_equity"
CHUNK_TOKENS = 1024
OVERLAP_TOKENS = 205  # ~20% of chunk size

_enc = tiktoken.get_encoding("cl100k_base")

# Month-name → zero-padded number for date parsing
_MONTHS = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[str]:
    """Split text into overlapping token-count-based chunks."""
    tokens = _enc.encode(text)
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(_enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def _infer_metadata(source: str, filename: str) -> dict:
    """Derive doc_type, date, and company from source folder + filename."""
    meta: dict = {"source": source, "filename": filename, "company": ""}

    if source == "bsp":
        meta["doc_type"] = "monetary_policy"
        # e.g. MonetaryPolicySummary_December2024
        fn_lower = filename.lower()
        for month, num in _MONTHS.items():
            if month in fn_lower:
                year_m = re.search(r"(\d{4})", filename)
                meta["date"] = f"{year_m.group(1)}-{num}" if year_m else ""
                break
        else:
            year_m = re.search(r"(\d{4})", filename)
            meta["date"] = year_m.group(1) if year_m else ""

    elif source == "amro":
        meta["doc_type"] = "regional_outlook"
        year_m = re.search(r"(\d{4})", filename)
        meta["date"] = year_m.group(1) if year_m else ""

    elif source == "pse":
        meta["doc_type"] = "annual_report"
        year_m = re.search(r"(\d{4})", filename)
        meta["date"] = year_m.group(1) if year_m else ""
        fn_lower = filename.lower()
        if "bdo" in fn_lower:
            meta["company"] = "BDO Unibank"
        elif "smph" in fn_lower or "smphi" in fn_lower:
            meta["company"] = "SM Prime Holdings"
        elif "ayala" in fn_lower or "integrated" in fn_lower:
            meta["company"] = "Ayala Corporation"

    return meta


def get_collection(reset: bool = False) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(processed_dir: str, reset: bool = False) -> int:
    """Chunk, embed, and upsert all processed .txt files into ChromaDB."""
    collection = get_collection(reset=reset)
    root = Path(processed_dir)
    total_chunks = 0

    for source_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        source = source_dir.name
        for txt_file in sorted(source_dir.glob("*.txt")):
            text = txt_file.read_text(encoding="utf-8")
            if not text.strip():
                print(f"  Skipping empty file: {txt_file.name}")
                continue

            chunks = chunk_text(text)
            meta_base = _infer_metadata(source, txt_file.name)

            docs, metas, ids = [], [], []
            for i, chunk in enumerate(chunks):
                chunk_id = hashlib.md5(f"{source}/{txt_file.name}::{i}".encode()).hexdigest()
                docs.append(chunk)
                metas.append({**meta_base, "chunk_index": i, "total_chunks": len(chunks)})
                ids.append(chunk_id)

            print(f"  Embedding {source}/{txt_file.name} ({len(chunks)} chunks)…", end=" ", flush=True)
            embeddings = embed_texts(docs)
            collection.upsert(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
            total_chunks += len(chunks)
            print("done")

    return total_chunks


def query(question: str, n_results: int = 5) -> list[dict]:
    """Return top-k chunks most similar to the question."""
    collection = get_collection()
    q_emb = embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"text": doc, "metadata": meta, "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]
