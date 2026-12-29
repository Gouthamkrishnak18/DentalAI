"""Local document loader for DentalAI RAG knowledge base (Markdown/TXT/JSON)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class KnowledgeDocument:
    doc_id: str
    content: str
    domain: str  # "dental" or "clinic"
    source_path: str
    metadata: dict[str, Any]


def load_directory(root_dir: Path, domain: str) -> list[KnowledgeDocument]:
    """Load .md, .txt, and .json documents from a knowledge base folder."""
    if domain not in {"dental", "clinic"}:
        raise ValueError(f"domain must be 'dental' or 'clinic', got '{domain}'")
    if not root_dir.exists():
        return []

    docs: list[KnowledgeDocument] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.name == "README.md" or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(
                    KnowledgeDocument(
                        doc_id=f"{domain}:{path.stem}",
                        content=text,
                        domain=domain,
                        source_path=str(path),
                        metadata={"filename": path.name, "format": suffix.lstrip(".")},
                    )
                )
        elif suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            text = json.dumps(data, indent=2, ensure_ascii=False)
            docs.append(
                KnowledgeDocument(
                    doc_id=f"{domain}:{path.stem}",
                    content=text,
                    domain=domain,
                    source_path=str(path),
                    metadata={"filename": path.name, "format": "json"},
                )
            )
    return docs
