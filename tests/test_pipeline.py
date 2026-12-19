from pathlib import Path

from app.rag.parser import extract_pdf
from app.rag.chunker import chunk_pages


def test_pdf_pipeline():
    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "documents"
        / "unit1.pdf"
    )

    pages = extract_pdf(str(pdf_path))

    chunks = chunk_pages(
        pages,
        chunk_size=120,
        overlap=30
    )

    print("Total PDF pages:", len(pages))
    print("Total chunks:", len(chunks))
    print("\nFirst chunk:")
    print(chunks[0]["text"])
    print("\nFirst chunk page:", chunks[0]["page"])

    assert len(pages) == 37
    assert len(chunks) > 0
    assert "page" in chunks[0]
    assert "text" in chunks[0]