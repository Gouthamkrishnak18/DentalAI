"""Text chunking utilities for DentalAI local RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.document_loader import KnowledgeDocument


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    domain: str
    text: str
    metadata: dict[str, Any]


def chunk_document(
    doc: KnowledgeDocument,
    chunk_size: int = 600,
    overlap: int = 80,
) -> list[TextChunk]:
    """Split a KnowledgeDocument into overlapping character-bounded word chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    words = doc.content.split()
    if not words:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    while start < len(words):
        end = start
        char_len = 0
        while end < len(words) and char_len + len(words[end]) + 1 <= chunk_size:
            char_len += len(words[end]) + 1
            end += 1
        if end == start:
            end = start + 1
        text = " ".join(words[start:end])
        chunks.append(
            TextChunk(
                chunk_id=f"{doc.doc_id}::chunk_{idx:04d}",
                doc_id=doc.doc_id,
                domain=doc.domain,
                text=text,
                metadata={
                    **doc.metadata,
                    "doc_id": doc.doc_id,
                    "domain": doc.domain,
                    "source_path": doc.source_path,
                    "chunk_index": idx,
                },
            )
        )
        if end >= len(words):
            break
        # Approximate word overlap based on character overlap target
        back_chars = 0
        new_start = end
        while new_start > start and back_chars < overlap:
            new_start -= 1
            back_chars += len(words[new_start]) + 1
        start = max(new_start, start + 1)
        idx += 1
    return chunks
