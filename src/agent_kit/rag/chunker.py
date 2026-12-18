from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    content: str
    chunk_index: int
    source: str = ""
    page: int | None = None
    start: int = 0
    end: int = 0


def chunk_document(
    doc_id: str,
    title: str,
    category: str,
    content: str,
    chunk_size: int = 240,
    overlap: int = 40,
    *,
    source: str = "",
    page: int | None = None,
    index_offset: int = 0,
    respect_boundaries: bool = False,
) -> list[DocumentChunk]:
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError(
            "chunk size must be positive and overlap smaller than chunk size"
        )
    text = content.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if respect_boundaries and end < len(text):
            low = start + max(overlap + 1, chunk_size // 2)
            boundaries = [
                text.rfind(sep, low, end) + len(sep)
                for sep in ("\n\n", "\n", "。", "；", ". ")
                if text.rfind(sep, low, end) >= low
            ]
            if boundaries:
                end = max(boundaries)
        idx = index_offset + len(chunks)
        part = text[start:end].strip()
        if part:
            chunks.append(
                DocumentChunk(
                    f"{doc_id}#{idx}",
                    doc_id,
                    title,
                    category,
                    part,
                    idx,
                    source,
                    page,
                    start,
                    end,
                )
            )
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks
