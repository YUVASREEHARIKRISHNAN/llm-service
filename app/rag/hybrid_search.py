
from rank_bm25 import BM25Okapi

from app.rag.embeddings import create_embeddings
from app.rag.vector_store import load_vector_store


def reciprocal_rank_fusion(
    result_lists,
    k=60,
    top_k=20
):
    scores = {}
    documents = {}

    for results in result_lists:
        for rank, document in enumerate(results, start=1):
            key = (document["page"], document["text"])

            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            documents[key] = document

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    fused_results = []

    for key in ranked_keys[:top_k]:
        result = documents[key].copy()
        result["rrf_score"] = scores[key]
        fused_results.append(result)

    return fused_results


def hybrid_search(query, top_k=20, persist_dir="data/processed"):
    if not query.strip():
        return []

    index, chunks = load_vector_store(persist_dir)

    # BM25 keyword search
    tokenized_chunks = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    bm25_scores = bm25.get_scores(query.lower().split())

    bm25_positions = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:top_k]

    bm25_results = [chunks[i] for i in bm25_positions]

    # FAISS semantic search
    query_vector = create_embeddings([query])

    scores, positions = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    vector_results = [
        chunks[position]
        for position in positions[0]
        if position != -1
    ]

    # Combine rankings using RRF
    return reciprocal_rank_fusion(
        [bm25_results, vector_results],
        top_k=top_k
    )
