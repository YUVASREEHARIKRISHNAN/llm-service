
from app.rag.hybrid_search import hybrid_search
from app.rag.reranker import rerank_chunks


def retrieve_relevant_chunks(
    query,
    persist_dir="data/processed",
    initial_top_k=20,
    final_top_k=5
):
    if not query.strip():
        return []

    # Step 1: Retrieve top 20 using hybrid search
    candidates = hybrid_search(
        query,
        top_k=initial_top_k,
        persist_dir=persist_dir
    )

    # Step 2: Rerank candidates and select best 5
    results = rerank_chunks(
        query,
        candidates,
        top_k=final_top_k
    )

    return results
