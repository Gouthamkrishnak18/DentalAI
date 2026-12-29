"""Local RAG indexing and source-aware retrieval for DentalAI (Phase 10).

Uses ChromaDB + SentenceTransformers when installed. Also includes a pure-Python
TF-IDF lexical fallback (`LocalLexicalRAGStore`) so retrieval works cleanly and
testably with zero external downloads or API calls in lightweight environments.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.chunking import TextChunk
from rag.embeddings import LocalEmbedder

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "my", "of", "on", "or", "should", "the",
    "to", "was", "what", "when", "why", "with", "you", "your",
}


@dataclass
class RetrievedContext:
    chunk_id: str
    domain: str
    text: str
    score: float
    metadata: dict[str, Any]


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class LocalLexicalRAGStore:
    """Zero-dependency local TF-IDF cosine retriever separating `dental` and `clinic`."""

    def __init__(self) -> None:
        self._chunks: dict[str, list[TextChunk]] = {"dental": [], "clinic": []}
        self._tf: dict[str, list[Counter[str]]] = {"dental": [], "clinic": []}
        self._idf: dict[str, dict[str, float]] = {"dental": {}, "clinic": {}}

    def index_chunks(self, domain: str, chunks: list[TextChunk]) -> int:
        if domain not in {"dental", "clinic"}:
            raise ValueError(f"Unknown domain: {domain}")
        self._chunks[domain] = list(chunks)
        tf_list = [Counter(_tokenize(c.text)) for c in chunks]
        df: Counter[str] = Counter()
        for tf in tf_list:
            for tok in tf:
                df[tok] += 1
        n = max(len(chunks), 1)
        idf = {tok: math.log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()}
        self._tf[domain] = tf_list
        self._idf[domain] = idf
        return len(chunks)

    def retrieve(self, domain: str, query: str, top_k: int = 3, min_score: float = 0.08) -> list[RetrievedContext]:
        chunks = self._chunks.get(domain, [])
        if not chunks:
            return []
        q_tf = Counter(_tokenize(query))
        if not q_tf:
            return []
        idf = self._idf[domain]
        q_vec = {t: cnt * idf.get(t, 0.0) for t, cnt in q_tf.items() if t in idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return []

        scored: list[tuple[float, int]] = []
        for idx, d_tf in enumerate(self._tf[domain]):
            dot = 0.0
            d_sq = 0.0
            for t, cnt in d_tf.items():
                w = cnt * idf.get(t, 0.0)
                d_sq += w * w
                if t in q_vec:
                    dot += w * q_vec[t]
            d_norm = math.sqrt(d_sq)
            if d_norm == 0.0:
                continue
            sim = dot / (q_norm * d_norm)
            if sim >= min_score:
                scored.append((sim, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[RetrievedContext] = []
        for sim, idx in scored[:top_k]:
            chunk = chunks[idx]
            results.append(
                RetrievedContext(
                    chunk_id=chunk.chunk_id,
                    domain=domain,
                    text=chunk.text,
                    score=round(float(sim), 4),
                    metadata=chunk.metadata,
                )
            )
        return results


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


def build_default_retriever(
    dental_dir: Path,
    clinic_dir: Path | None = None,
    persist_dir: Path | None = None,
    prefer_chroma: bool = True,
) -> tuple[Any, str, dict[str, int]]:
    """Build either persistent ChromaDB RAG or LocalLexicalRAGStore from knowledge_base/."""
    from rag.chunking import chunk_document
    from rag.document_loader import load_directory

    dental_chunks: list[TextChunk] = []
    for doc in load_directory(dental_dir, domain="dental"):
        dental_chunks.extend(chunk_document(doc, chunk_size=650, overlap=90))

    clinic_chunks: list[TextChunk] = []
    if clinic_dir is not None and clinic_dir.exists():
        for doc in load_directory(clinic_dir, domain="clinic"):
            clinic_chunks.extend(chunk_document(doc, chunk_size=500, overlap=60))

    if prefer_chroma and persist_dir is not None:
        try:
            store = DentalRAGStore(persist_dir=persist_dir)
            d_cnt = store.index_chunks("dental", dental_chunks)
            c_cnt = store.index_chunks("clinic", clinic_chunks)
            return store, "chromadb_sentence_transformers", {"dental": d_cnt, "clinic": c_cnt}
        except Exception:
            pass

    lex = LocalLexicalRAGStore()
    d_cnt = lex.index_chunks("dental", dental_chunks)
    c_cnt = lex.index_chunks("clinic", clinic_chunks)
    return lex, "local_tfidf_lexical", {"dental": d_cnt, "clinic": c_cnt}
