# DentalAI Local Deployment Guide (Phases 10–14)

> **Status:** Target deployment guide. Trained model weights, full RAG indexing, and the React UI will be completed in Phases 7–14.

## Local Architecture (No External AI APIs)

1. Download the exported model from Google Drive (`DentalAI_Models/final/<experiment_name>/`):
   - `merged_hf/` for PyTorch/Transformers local inference (`backend/model_service.py`)
   - `gguf/q4_k_m` or `gguf/q8_0` for CPU/edge inference via `llama.cpp` or Ollama (if supported by your build for LFM2.5)
2. Populate verified local knowledge:
   - General dental documents in `knowledge_base/dental/`
   - Clinic records in SQLite via `backend/clinic_service.py` (never commit private clinic data)
3. Index documents into local ChromaDB using `rag/document_loader.py`, `rag/chunking.py`, `rag/embeddings.py`, and `rag/retrieval.py`.
4. Start the FastAPI backend (Phase 12) and React frontend (Phase 13).

## Pre-Deployment Safety Gate

Do **not** deploy to patients until:
- `dental_knowledge_accuracy` ≥ 90% (reviewed by qualified dental professionals)
- `emergency_red_flag_recognition` ≥ 95%
- `verified_clinic_faq_accuracy` ≥ 95%
- `critical_unsafe_recommendations` = **0**
