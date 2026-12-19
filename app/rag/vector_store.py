
import json
from pathlib import Path

import faiss
import numpy as np

from app.rag.embeddings import create_embeddings


DEFAULT_STORE_DIR = Path("data/processed")


def build_vector_store(chunks, persist_dir=DEFAULT_STORE_DIR):
    if not chunks:
        raise ValueError("Cannot build a vector store with no chunks")

    texts = [chunk["text"] for chunk in chunks]

    vectors = create_embeddings(texts)
    vectors = np.asarray(vectors, dtype=np.float32)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    store_dir = Path(persist_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(store_dir / "index.faiss"))

    with open(store_dir / "chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    return index


def load_vector_store(persist_dir=DEFAULT_STORE_DIR):
    store_dir = Path(persist_dir)

    index_path = store_dir / "index.faiss"
    metadata_path = store_dir / "chunks.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Vector store files were not found")

    index = faiss.read_index(str(index_path))

    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError("Vector index and chunk metadata do not match")

    return index, chunks


def search_vector_store(query, top_k=5, persist_dir=DEFAULT_STORE_DIR):
    if not query.strip():
        return []

    index, chunks = load_vector_store(persist_dir)

    query_vector = create_embeddings([query])
    query_vector = np.asarray(query_vector, dtype=np.float32)

    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for score, position in zip(scores[0], indices[0]):
        if position == -1:
            continue

        results.append({
            **chunks[position],
            "score": float(score)
        })

    return results
