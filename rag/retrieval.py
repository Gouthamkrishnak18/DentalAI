"""Source-aware local ChromaDB retrieval for DentalAI (Phase 10).

Separates `dental` (general clinical knowledge) and `clinic` (clinic-specific knowledge)
collections so retrieval remains verifiable and attributed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.chunking import TextChunk
from rag.embeddings import LocalEmbedder


@dataclass
class RetrievedContext:
    chunk_id: str
    domain: str
    text: str
    score: float
    metadata: dict[str, Any]


class DentalRAGStore:
    """Persistent local ChromaDB vector store with separate dental/clinic collections."""

    def __init__(self, persist_dir: Path, embedder: LocalEmbedder | None = None) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.embedder = embedder or LocalEmbedder()

    def _collection(self, domain: str):
        if domain not in {"dental", "clinic"}:
            raise ValueError(f"Unknown domain: {domain}")
        return self.client.get_or_create_collection(name=f"dentalai_{domain}")

    def index_chunks(self, domain: str, chunks: list[TextChunk]) -> int:
        if not chunks:
            return 0
        col = self._collection(domain)
        embeddings = self.embedder.embed([c.text for c in chunks])
        col.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )
        return len(chunks)

    def retrieve(self, domain: str, query: str, top_k: int = 4) -> list[RetrievedContext]:
        col = self._collection(domain)
        if col.count() == 0:
            return []
        q_emb = self.embedder.embed([query])[0]
        res = col.query(query_embeddings=[q_emb], n_results=min(top_k, col.count()))
        results: list[RetrievedContext] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            results.append(
                RetrievedContext(
                    chunk_id=cid,
                    domain=domain,
                    text=doc,
                    score=float(1.0 - dist),
                    metadata=meta or {},
                )
            )
        return results
