from app.rag.chunker import chunk_text


def test_chunk_text():
    text = " ".join([f"word{i}" for i in range(250)])

    chunks = chunk_text(text, chunk_size=120, overlap=30)

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 120
    assert len(chunks[1].split()) == 120

    print("Total chunks:", len(chunks))
    print("First chunk words:", len(chunks[0].split()))