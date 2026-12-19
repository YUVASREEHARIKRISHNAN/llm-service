from pathlib import Path
from app.rag.parser import extract_pdf

PDF_PATH = Path(__file__).resolve().parents[1] / "data" / "documents" / "unit1.pdf"


def test_extract_pdf():
    pages = extract_pdf(str(PDF_PATH))

    assert len(pages) == 37
    assert pages[1]["text"].strip()

    print("Total pages:", len(pages))
    print("Page 2 content:")
    print(pages[1]["text"][:1000])