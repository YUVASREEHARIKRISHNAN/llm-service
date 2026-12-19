
from sentence_transformers import CrossEncoder


_model = None


def get_reranker():
    global _model

    if _model is None:
        _model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _model


def rerank_chunks(query, chunks, top_k=5):
    if not query.strip() or not chunks:
        return []

    model = get_reranker()

    pairs = [
        [query, chunk["text"]]
        for chunk in chunks
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    results = []

    for chunk, score in ranked[:top_k]:
        result = chunk.copy()
        result["rerank_score"] = float(score)
        results.append(result)

    return results
