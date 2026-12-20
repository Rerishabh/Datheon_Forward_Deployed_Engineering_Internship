"""Deterministic document chunking with exact character offset tracking."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    """A deterministic slice of a source document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., gt=0)
    text: str = Field(..., min_length=1)


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary near max_end, preferring paragraphs then whitespace."""
    min_split = start + max(1, (max_end - start) // 3)

    for separator in ("\n\n", "\n"):
        idx = text.rfind(separator, min_split, max_end)
        if idx != -1:
            return idx

    for idx in range(max_end, min_split - 1, -1):
        if text[idx - 1].isspace():
            return idx

    return max_end


def chunk_document(
    doc_id: str,
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[DocumentChunk]:
    """Split a document into deterministic, overlapping chunks.

    Character offsets (`char_start`, `char_end`) always index into the original
    `text` such that `text[chunk.char_start:chunk.char_end] == chunk.text`.
    """
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    clean_doc_id = doc_id.strip()
    n = len(text)
    chunks: list[DocumentChunk] = []
    start = 0
    chunk_index = 0

    while start < n:
        # Advance past leading whitespace so chunk_start aligns with actual text.
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        max_end = min(start + chunk_size, n)
        end = n if max_end == n else _find_split_point(text, start, max_end)

        # Trim trailing whitespace from this slice without losing offset accuracy.
        c_end = end
        while c_end > start and text[c_end - 1].isspace():
            c_end -= 1

        if c_end > start:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{clean_doc_id}::chunk_{chunk_index:04d}",
                    doc_id=clean_doc_id,
                    chunk_index=chunk_index,
                    char_start=start,
                    char_end=c_end,
                    text=text[start:c_end],
                )
            )
            chunk_index += 1

        if end >= n:
            break

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks
