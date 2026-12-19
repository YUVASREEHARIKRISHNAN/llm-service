
from app.rag.hybrid_search import (
    reciprocal_rank_fusion,
    hybrid_search,
)


def test_reciprocal_rank_fusion():
    bm25_results = [
        {"page": 1, "text": "Network connects devices."},
        {"page": 2, "text": "Network performance and reliability."},
    ]

    vector_results = [
        {"page": 2, "text": "Network performance and reliability."},
        {"page": 3, "text": "Transmission medium carries data."},
    ]

    results = reciprocal_rank_fusion(
        [bm25_results, vector_results],
        top_k=3
    )

    assert len(results) == 3
    assert results[0]["page"] == 2
    assert "rrf_score" in results[0]


def test_hybrid_search_with_pdf(tmp_path):
    from pathlib import Path
    from app.rag.pipeline import index_pdf

    pdf_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "documents"
        / "unit1.pdf"
    )

    index_pdf(str(pdf_path), persist_dir=tmp_path)

    results = hybrid_search(
        "What are the criteria of a network?",
        top_k=5,
        persist_dir=tmp_path
    )

    assert len(results) > 0
    assert len(results) <= 5
    assert all("rrf_score" in result for result in results)
