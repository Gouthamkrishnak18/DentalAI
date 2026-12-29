# DentalAI Architecture

## Overview

DentalAI combines a compact, fine-tuned Small Language Model (`LiquidAI/LFM2.5-230M`) with deterministic medical safety guardrails, a verified local dental RAG knowledge base, and a structured clinic SQLite database—running **100% locally** after training on Google Colab.

```text
Patient (React Frontend - Phase 13)
        │
        ▼
FastAPI Backend (Phase 12)
  ├── Safety Guardrails (pre-screen emergencies + post-screen output)
  ├── ClinicService (SQLite: exact hours, fees, dentists, contacts)
  ├── DentalRAGStore (ChromaDB + local SentenceTransformers)
  │     ├── dentalai_dental  (general reviewed dental knowledge)
  │     └── dentalai_clinic  (clinic policies & FAQs)
  └── LocalModelService (fine-tuned LFM2.5-230M HF / GGUF export)
```

## Base Model Architecture Notes

- **Primary model:** `LiquidAI/LFM2.5-230M` (instruction-tuned, ~230M params)
- **Comparison model:** `LiquidAI/LFM2.5-230M-Base` (raw pre-trained base)
- **Backbone:** Hybrid LFM2.5 architecture (8 gated short-range LIV convolution blocks + 6 Grouped-Query Attention blocks, 14 layers total, vocab 65,536, max context 32,768)
- **Chat format:** ChatML-style (`<|startoftext|><|im_start|>role\ncontent<|im_end|>\n`)
- **LoRA candidate target modules:** `q_proj`, `k_proj`, `v_proj`, `out_proj` (attention), `in_proj` (gated short convolutions), `w1`, `w2`, `w3` (MLP) — dynamically verified against `model.named_modules()` at runtime before attaching LoRA.
- **License:** LFM Open License v1.0 (review terms before commercial clinic deployment).

## Separation of Concerns

| Concern | Mechanism |
|---|---|
| Dental concepts, terminology, communication style | LoRA SFT on reviewed dental instruction dataset |
| Detailed/updated clinical references | Local RAG (`dentalai_dental` ChromaDB collection) |
| Clinic-specific hours, fees, dentists, insurance | Structured SQLite queries + `dentalai_clinic` collection |
| Red-flag emergencies & unsafe recommendation blocking | Training data rules + deterministic `scripts/safety_rules.py` + `backend/safety.py` |

## Training & Storage Topology

- **GitHub (`DentalAI`):** Source code, YAML configs, schemas, scripts, executable Colab notebooks, docs. No weights, checkpoints, secrets, or patient data.
- **Google Colab (GPU):** Primary training, evaluation, and export runtime.
- **Google Drive (`DentalAI_Models/`):** Persistent datasets, experiments, checkpoints, LoRA adapters, evaluation reports, and versioned final exports.
