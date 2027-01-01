"""Text chunking with overlap (char-based for clarity; production uses tokens)."""
from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """Split ``text`` into overlapping character chunks.

    Args:
        text: input document.
        chunk_size: max characters per chunk (> 0).
        overlap: characters shared between consecutive chunks, [0, chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks
