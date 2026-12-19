from app.rag.embeddings import create_embeddings


def test_create_embeddings():
    texts = [
        "A network connects multiple devices.",
        "Computers communicate through networks."
    ]

    vectors = create_embeddings(texts)

    assert vectors.shape == (2, 384)

    print("Embedding shape:", vectors.shape)
    print("Embedding test passed!")