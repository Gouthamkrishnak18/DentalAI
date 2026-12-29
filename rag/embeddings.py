"""Local embedding wrapper for DentalAI RAG (Phase 10).

Requires `sentence-transformers` at runtime (installed in local deployment environment).
"""

from __future__ import annotations

from typing import Sequence

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbedder:
    """Lazy-loading local SentenceTransformers embedding generator."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._ensure_loaded()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return vectors.tolist()
