
from app.rag.vector_store import (
    build_vector_store,
    load_vector_store,
    search_vector_store,
)


def test_vector_store_save_load_search(tmp_path):
    chunks = [
        {
            "page": 1,
            "text": "A computer network connects multiple devices."
        },
        {
            "page": 2,
            "text": "Network performance depends on reliability and security."
        },
        {
            "page": 3,
            "text": "The transmission medium carries data between devices."
        }
    ]

    build_vector_store(chunks, persist_dir=tmp_path)

    index, saved_chunks = load_vector_store(persist_dir=tmp_path)

    assert index.ntotal == 3
    assert len(saved_chunks) == 3

    results = search_vector_store(
        "What affects network performance?",
        top_k=2,
        persist_dir=tmp_path
    )

    assert len(results) == 2
    assert all("score" in result for result in results)
    assert all("page" in result for result in results)
