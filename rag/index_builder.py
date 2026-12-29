"""CLI to index DentalAI local knowledge base into ChromaDB (or verify lexical index)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.retrieval import build_default_retriever


def main() -> int:
    parser = argparse.ArgumentParser(description="Build local DentalAI RAG index.")
    parser.add_argument("--dental-dir", type=Path, default=Path("knowledge_base/dental"))
    parser.add_argument("--clinic-dir", type=Path, default=Path("knowledge_base/clinic"))
    parser.add_argument("--persist-dir", type=Path, default=Path("chroma_db"))
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--test-query", default="Why do gums bleed when brushing?")
    args = parser.parse_args()

    store, backend, counts = build_default_retriever(
        dental_dir=args.dental_dir,
        clinic_dir=args.clinic_dir,
        persist_dir=args.persist_dir,
        prefer_chroma=not args.lexical_only,
    )
    hits = store.retrieve("dental", args.test_query, top_k=3)
    print(
        json.dumps(
            {
                "backend": backend,
                "indexed_chunks": counts,
                "test_query": args.test_query,
                "top_hits": [
                    {"chunk_id": h.chunk_id, "score": h.score, "source": h.metadata.get("filename")}
                    for h in hits
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
