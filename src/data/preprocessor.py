import re
from pathlib import Path


def clean_text(text: str) -> str:
    """Normalise whitespace, strip page-number-only lines, collapse repeated newlines."""
    lines = text.splitlines()

    cleaned = []
    for line in lines:
        stripped = line.strip()
        # Drop standalone page numbers and "Page N of M" footers
        if re.fullmatch(r"\d+", stripped):
            continue
        if re.fullmatch(r"[Pp]age\s+\d+\s+of\s+\d+", stripped):
            continue
        cleaned.append(stripped)

    joined = "\n".join(cleaned)
    joined = re.sub(r"[ \t]+", " ", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)

    return joined.strip()


def save_processed(texts: dict, output_dir: str) -> None:
    """Save each {filename: text} entry as a .txt file in output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for filename, text in texts.items():
        stem = Path(filename).stem
        dest = out / f"{stem}.txt"
        dest.write_text(text, encoding="utf-8")
