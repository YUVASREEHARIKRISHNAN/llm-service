
from app.rag.retriever import retrieve_relevant_chunks


def test_retrieve_relevant_chunks(monkeypatch):
    candidates = [
        {"page": i, "text": f"Network information chunk {i}"}
        for i in range(1, 21)
    ]

    def fake_hybrid_search(query, top_k, persist_dir):
        assert top_k == 20
        return candidates

    def fake_rerank_chunks(query, chunks, top_k):
        assert len(chunks) == 20
        return [
            {**chunk, "rerank_score": 0.9}
            for chunk in chunks[:top_k]
        ]

    monkeypatch.setattr(
        "app.rag.retriever.hybrid_search",
        fake_hybrid_search
    )

    monkeypatch.setattr(
        "app.rag.retriever.rerank_chunks",
        fake_rerank_chunks
    )

    results = retrieve_relevant_chunks(
        "What is a computer network?"
    )

    assert len(results) == 5
    assert all("rerank_score" in item for item in results)


def test_empty_query():
    assert retrieve_relevant_chunks("") == []
