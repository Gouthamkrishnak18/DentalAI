"""FastAPI entrypoint for DentalAI local backend (Phase 12 — awaiting trained model).

Currently exposes `/health` and `/safety/check`. Full `/chat` wiring with local RAG
and fine-tuned model weights will be completed in Phases 10–12.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from backend.safety import screen_user_message

app = FastAPI(title="DentalAI Local API", version="0.1.0-dev")


class SafetyCheckRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "phase": "phase1_scaffold",
        "model_loaded": "false",
    }


@app.post("/safety/check")
def safety_check(payload: SafetyCheckRequest) -> dict[str, object]:
    return screen_user_message(payload.message)
