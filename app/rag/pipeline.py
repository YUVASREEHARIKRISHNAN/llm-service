
from pathlib import Path

from app.rag.parser import extract_pdf
from app.rag.chunker import chunk_pages
from app.rag.vector_store import build_vector_store


def index_pdf(
    pdf_path: str,
    persist_dir="data/processed",
    chunk_size=120,
    overlap=30
):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Step 1: Extract text from PDF pages
    pages = extract_pdf(str(pdf_path))

    # Step 2: Split extracted text into chunks
    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap
    )

    if not chunks:
        raise ValueError("No text could be extracted from the PDF")

    # Step 3: Create and save vector embeddings
    build_vector_store(
        chunks,
        persist_dir=persist_dir
    )

    return {
        "pages": len(pages),
        "chunks": len(chunks),
        "indexed": True
    }
