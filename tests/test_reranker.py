
from app.rag.reranker import rerank_chunks


def test_rerank_chunks(monkeypatch):
    class FakeReranker:
        def predict(self, pairs):
            return [0.2, 0.9, 0.5, 0.8, 0.1, 0.7]

    monkeypatch.setattr(
        "app.rag.reranker.get_reranker",
        lambda: FakeReranker()
    )

    chunks = [
        {"page": i, "text": f"Chunk {i}"}
        for i in range(1, 7)
    ]

    results = rerank_chunks(
        "What is network reliability?",
        chunks,
        top_k=5
    )

    assert len(results) == 5
    assert results[0]["page"] == 2
    assert results[0]["rerank_score"] == 0.9


def test_rerank_empty_chunks():
    assert rerank_chunks("network", []) == []
