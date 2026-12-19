
from pathlib import Path

from app.rag.pipeline import index_pdf


def test_index_pdf(tmp_path):
    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "documents"
        / "unit1.pdf"
    )

    result = index_pdf(
        str(pdf_path),
        persist_dir=tmp_path
    )

    assert result["pages"] == 37
    assert result["chunks"] > 0
    assert result["indexed"] is True

    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "chunks.json").exists()
