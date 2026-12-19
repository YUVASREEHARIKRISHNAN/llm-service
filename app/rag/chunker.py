def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30):
    """
    Split text into chunks of approximately 120 words
    with 30 words of overlap.
    """

    words = text.split()

    if not words:
        return []

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def chunk_pages(pages, chunk_size=120, overlap=30):
    """
    Chunk PDF pages while preserving page numbers.
    """

    all_chunks = []

    for page in pages:
        text = page["text"]

        chunks = chunk_text(text, chunk_size, overlap)

        for chunk in chunks:
            all_chunks.append({
                "page": page["page"],
                "text": chunk
            })

    return all_chunks