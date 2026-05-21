import pdfplumber
from pathlib import Path
from tqdm import tqdm


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF, skipping header/footer regions (top/bottom 50px)."""
    pages_text = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            height = page.height
            cropped = page.within_bbox((0, 50, page.width, height - 50))
            text = cropped.extract_text()
            if text:
                pages_text.append(text)

    return "\n".join(pages_text).encode("utf-8", errors="ignore").decode("utf-8")


def batch_extract(folder_path: str) -> dict[str, str]:
    """Extract text from all PDFs in a folder. Returns {filename: text}."""
    folder = Path(folder_path)
    results = {}

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"  No PDFs found in {folder}")
        return results

    for pdf_file in tqdm(pdf_files, desc=folder.name, unit="pdf"):
        try:
            results[pdf_file.name] = extract_text_from_pdf(str(pdf_file))
        except Exception as e:
            print(f"\nFailed {pdf_file.name}: {e}")
            results[pdf_file.name] = ""

    return results
