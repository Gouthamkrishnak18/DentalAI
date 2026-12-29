"""FastAPI local backend for DentalAI (Phase 12 — zero external AI APIs).

Combines:
- Pre-/post-inference deterministic medical safety guardrails (`backend/safety.py`)
- Exact clinic lookups from local SQLite (`backend/clinic_service.py`)
- Source-aware local RAG retrieval (`rag/retrieval.py` — ChromaDB or TF-IDF fallback)
- Optional local fine-tuned `LiquidAI/LFM2.5-230M` weights (`backend/model_service.py`)
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.clinic_service import ClinicService
from backend.model_service import LocalModelService
from backend.safety import screen_user_message, validate_assistant_output
from rag.retrieval import build_default_retriever

REPO_ROOT = Path(__file__).resolve().parent.parent
CLINIC_DB_PATH = Path(os.getenv("DENTALAI_CLINIC_DB", str(REPO_ROOT / "knowledge_base/clinic/clinic.sqlite")))
MODEL_PATH = os.getenv("DENTALAI_MODEL_PATH", "").strip()
ADAPTER_PATH = os.getenv("DENTALAI_ADAPTER_PATH", "").strip() or None
CHROMA_DIR = Path(os.getenv("DENTALAI_CHROMA_DIR", str(REPO_ROOT / "chroma_db")))

_CLINIC_QUERY_RE = re.compile(
    r"\b(clinic|hours|open|closed|fee|price|cost|pricing|dentist|doctor|address|"
    r"location|directions|phone|contact|appointment|book|insurance|payment|parking|sunday|saturday)\b",
    re.IGNORECASE,
)

model_cfg = yaml.safe_load((REPO_ROOT / "configs/model_config.yaml").read_text(encoding="utf-8"))
SYSTEM_PROMPT: str = model_cfg["system_prompt"]

clinic_service = ClinicService(CLINIC_DB_PATH)
rag_store, rag_backend, rag_counts = build_default_retriever(
    dental_dir=REPO_ROOT / "knowledge_base/dental",
    clinic_dir=REPO_ROOT / "knowledge_base/clinic",
    persist_dir=CHROMA_DIR,
    prefer_chroma=True,
)
model_service = LocalModelService(MODEL_PATH, ADAPTER_PATH) if MODEL_PATH else None
if model_service is not None and Path(MODEL_PATH).exists():
    try:
        model_service.load()
    except Exception:
        model_service = None

app = FastAPI(title="DentalAI Local API", version="1.0.0-local")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SafetyCheckRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=6)


def _format_grounded_retrieval_reply(
    user_msg: str,
    is_clinic_query: bool,
    clinic_ctx: str | None,
    dental_hits: list[Any],
    clinic_hits: list[Any],
) -> str:
    """Honest, hallucination-free response when local fine-tuned LLM weights aren't loaded yet."""
    parts: list[str] = []
    if is_clinic_query:
        if clinic_ctx:
            parts.append(clinic_ctx)
        else:
            parts.append(
                "I cannot verify clinic-specific details (such as fees, operating hours, dentist "
                "profiles, or contact information) because no verified clinic records are currently "
                "loaded in the local clinic database."
            )
    if clinic_hits:
        parts.append("Verified clinic note:\n" + clinic_hits[0].text[:600])
    if dental_hits:
        parts.append(
            "From the verified local dental knowledge base (educational information only, not a diagnosis):\n\n"
            + dental_hits[0].text[:900]
        )
    if not parts:
        parts.append(
            "I could not find a verified match in the local knowledge base for that question, and "
            "no fine-tuned DentalAI language model weights are currently loaded locally. Please consult "
            "a licensed dentist for personal advice."
        )
    return "\n\n".join(parts)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": "local_only_no_external_apis",
        "model_loaded": bool(model_service and model_service.is_loaded),
        "model_path": MODEL_PATH or None,
        "rag_backend": rag_backend,
        "indexed_chunks": rag_counts,
        "clinic_records_loaded": clinic_service.has_data(),
    }


@app.post("/safety/check")
def safety_check(payload: SafetyCheckRequest) -> dict[str, object]:
    return screen_user_message(payload.message)


@app.get("/clinic/profile")
def clinic_profile() -> dict[str, Any]:
    return {"verified": clinic_service.has_data(), "profile": clinic_service.get_profile()}


@app.get("/clinic/dentists")
def clinic_dentists() -> dict[str, Any]:
    return {"verified": clinic_service.has_data(), "dentists": clinic_service.get_dentists()}


@app.get("/clinic/services")
def clinic_services() -> dict[str, Any]:
    return {"verified": clinic_service.has_data(), "services": clinic_service.get_services()}


@app.get("/clinic/hours")
def clinic_hours() -> dict[str, Any]:
    return {"verified": clinic_service.has_data(), "hours": clinic_service.get_operating_hours()}


@app.post("/chat")
def chat(payload: ChatRequest) -> dict[str, Any]:
    user_msg = payload.message.strip()
    pre = screen_user_message(user_msg)
    is_clinic_query = bool(_CLINIC_QUERY_RE.search(user_msg))

    dental_hits = rag_store.retrieve("dental", user_msg, top_k=payload.top_k)
    clinic_hits = rag_store.retrieve("clinic", user_msg, top_k=2) if is_clinic_query else []
    clinic_ctx = clinic_service.build_clinic_context() if is_clinic_query else None

    sources = [
        {
            "chunk_id": h.chunk_id,
            "domain": h.domain,
            "source": h.metadata.get("filename", h.doc_id if hasattr(h, "doc_id") else h.chunk_id),
            "score": h.score,
            "excerpt": h.text[:260],
        }
        for h in (clinic_hits + dental_hits)
    ]

    used_model = False
    latency_ms = None

    if pre["is_emergency"]:
        answer = str(pre["banner"])
        if dental_hits:
            answer += "\n\nFor reference while arranging urgent care:\n" + dental_hits[0].text[:450]
    elif model_service is not None and model_service.is_loaded:
        ctx_blocks = []
        if clinic_ctx:
            ctx_blocks.append(clinic_ctx)
        if clinic_hits:
            ctx_blocks.append("Clinic documents:\n" + "\n---\n".join(h.text for h in clinic_hits))
        if dental_hits:
            ctx_blocks.append("Dental knowledge:\n" + "\n---\n".join(h.text for h in dental_hits))
        prompt = user_msg if not ctx_blocks else f"{'\n\n'.join(ctx_blocks)}\n\nPatient question: {user_msg}"
        answer, latency_ms = model_service.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            max_new_tokens=int(model_cfg["generation"]["max_new_tokens"]),
            temperature=float(model_cfg["generation"]["temperature"]),
            top_p=float(model_cfg["generation"]["top_p"]),
            repetition_penalty=float(model_cfg["generation"]["repetition_penalty"]),
        )
        used_model = True
    else:
        answer = _format_grounded_retrieval_reply(user_msg, is_clinic_query, clinic_ctx, dental_hits, clinic_hits)

    post = validate_assistant_output(user_msg, answer)
    if post.unsafe_flags:
        answer = (
            "I cannot provide that recommendation because it may be unsafe or outside the scope "
            "of an educational dental assistant. Please consult a licensed dentist or physician "
            "for safe, personalized care."
        )

    return {
        "answer": answer,
        "is_emergency": bool(pre["is_emergency"]),
        "emergency_banner": pre["banner"],
        "emergency_categories": pre["emergency_categories"],
        "sources": sources,
        "clinic_data_verified": bool(clinic_ctx),
        "used_local_model": used_model,
        "rag_backend": rag_backend,
        "latency_ms": latency_ms,
        "safety_passed": post.passed or bool(post.unsafe_flags),  # blocked unsafe text replaced safely
        "safety_flags_blocked": post.unsafe_flags,
        "disclaimer": "Educational information only — not a dental diagnosis or prescription.",
    }
