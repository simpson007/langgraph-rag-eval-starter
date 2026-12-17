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


def chunk_document(
    doc_id: str,
    title: str,
    category: str,
    content: str,
    chunk_size: int = 240,
    overlap: int = 40,
) -> list[DocumentChunk]:
    """
    按字符滑动窗口切分文档并保留重叠区与溯源元数据。
    短文档直接保留为单块，避免无意义割裂语义。
    """
    text = content.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [
            DocumentChunk(
                chunk_id=f"{doc_id}#0",
                doc_id=doc_id,
                title=title,
                category=category,
                content=text,
                chunk_index=0,
            )
        ]

    step = max(1, chunk_size - overlap)
    chunks: list[DocumentChunk] = []
    idx = 0
    for start in range(0, len(text), step):
        part = text[start : start + chunk_size].strip()
        if not part:
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}#{idx}",
                doc_id=doc_id,
                title=title,
                category=category,
                content=part,
                chunk_index=idx,
            )
        )
        idx += 1
        if start + chunk_size >= len(text):
            break

    return chunks
