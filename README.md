# DentalAI

**Specialized Local Dental Intelligence & Patient Assistance System Powered by Fine-Tuned `LiquidAI/LFM2.5-230M`**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gouthamkrishnak18/DentalAI/blob/main/notebooks/DentalAI_Colab_Training.ipynb)

DentalAI is an end-to-end engineering project combining:
- A LoRA fine-tuned **`LiquidAI/LFM2.5-230M`** Small Language Model (hybrid gated short-range convolution + GQA backbone)
- A deterministic **medical safety guardrail layer** (dataset-time, eval-time, and runtime)
- A **100% local RAG pipeline** (SentenceTransformers + ChromaDB) separating general dental knowledge from clinic-specific knowledge
- A structured **verified clinic SQLite store** for exact hours, fees, dentists, and contact info
- A **FastAPI backend** and **React patient-facing UI** (Phases 12–13)

**Language:** English only · **Training:** Google Colab (GPU) · **Persistent Artifacts:** Google Drive · **Source Control:** GitHub · **Deployment:** Local (zero external AI APIs).

---

## Project Status

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Repository creation, configs, schemas, scripts, safety rules, docs, unit tests | **Completed** |
| Phase 2 | Executable Google Colab notebooks (4 notebooks, 17-cell main trainer) | **Completed** |
| Phase 3–4 | Colab GPU check, LFM2.5-230M loading & baseline inference/evaluation | Pending (run on Colab GPU) |
| Phase 5 | Curated v1.0 dataset (`97` distinct records, all 9 categories) + `300`-case eval benchmark + HF importer | **Completed** (ready to scale to 5,500) |
| Phase 6 | Qualified dental professional clinical review & sign-off | Pending (human clinical review required) |
| Phase 7–9 | LoRA fine-tuning, Drive versioning & evaluation vs baseline | Pending (run on Colab GPU) |
| Phase 10 | Local RAG pipeline (ChromaDB + SentenceTransformers + TF-IDF fallback + NIDCR/CDC/WHO knowledge base) | **Completed (locally verified)** |
| Phase 11 | Verified clinic SQLite service + demo seed CLI (`scripts/seed_demo_clinic.py`) | **Completed (locally verified)** |
| Phase 12 | FastAPI backend (`/health`, `/safety/check`, `/clinic/*`, `/chat` with safety + RAG + optional local model) | **Completed** |
| Phase 13 | React + Vite patient-facing frontend (`frontend/`, builds cleanly) | **Completed (build verified)** |
| Phase 14–15 | Local Windows launcher (`scripts/run_local.ps1`), deployment docs & automated validation tests | **Completed** (final GGUF deploy pending Colab training) |

> **Honesty notice:** No model training has been executed yet. No training metrics or model benchmark scores are claimed in this repository. All curated dataset records remain honestly stamped `review_status: "needs_clinical_review"` until reviewed by a qualified dental professional.

---

## Notebooks (Google Colab)

| Notebook | Purpose | Link |
|---|---|---|
| `DentalAI_Colab_Training.ipynb` | 17-cell end-to-end LoRA SFT pipeline (GPU check → Drive → GitHub → Train → Save → Eval → Export) | [Open in Colab](https://colab.research.google.com/github/Gouthamkrishnak18/DentalAI/blob/main/notebooks/DentalAI_Colab_Training.ipynb) |
| `DentalAI_Dataset_Preparation.ipynb` | Validate, deduplicate, and create leakage-safe splits + Drive upload | [Open in Colab](https://colab.research.google.com/github/Gouthamkrishnak18/DentalAI/blob/main/notebooks/DentalAI_Dataset_Preparation.ipynb) |
| `DentalAI_Model_Evaluation.ipynb` | Compare `LFM2.5-230M`, `LFM2.5-230M-Base`, and fine-tuned DentalAI | [Open in Colab](https://colab.research.google.com/github/Gouthamkrishnak18/DentalAI/blob/main/notebooks/DentalAI_Model_Evaluation.ipynb) |
| `DentalAI_Inference_Testing.ipynb` | Interactive testing (symptoms, treatments, emergencies, clinic fallback) | [Open in Colab](https://colab.research.google.com/github/Gouthamkrishnak18/DentalAI/blob/main/notebooks/DentalAI_Inference_Testing.ipynb) |

---

## Repository Structure

```text
DentalAI/
├── README.md
├── requirements-colab.txt
├── .gitignore
├── configs/
│   ├── model_config.yaml
│   ├── training_config.yaml
│   └── evaluation_config.yaml
├── notebooks/
│   ├── DentalAI_Colab_Training.ipynb
│   ├── DentalAI_Dataset_Preparation.ipynb
│   ├── DentalAI_Model_Evaluation.ipynb
│   └── DentalAI_Inference_Testing.ipynb
├── dataset/
│   ├── README.md
│   ├── schemas/dental_example.schema.json
│   ├── processed/
│   └── evaluation/
├── scripts/
│   ├── safety_rules.py
│   ├── validate_dataset.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── export_model.py
├── rag/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   └── retrieval.py
├── backend/
│   ├── main.py
│   ├── model_service.py
│   ├── clinic_service.py
│   └── safety.py
├── frontend/
├── knowledge_base/
│   ├── dental/
│   └── clinic/
├── evaluation/
│   ├── test_cases.jsonl
│   └── metrics.py
├── tests/
│   └── test_phase1_validation.py
└── docs/
    ├── architecture.md
    ├── dataset_guidelines.md
    ├── training_guide.md
    └── deployment_guide.md
```

---

## Google Drive Storage Layout

```text
Google Drive/DentalAI_Models/
├── datasets/
├── experiments/
│   ├── dentalai_v001/
│   ├── dentalai_v002/
│   └── dentalai_v003/
├── checkpoints/
├── adapters/
├── evaluation_reports/
└── final/
```

---

## Local Verification Commands

```bash
# Run Phase 1 unit tests (configs, safety rules, dataset validator, splitter, metrics, notebooks)
pytest -v

# Validate a dataset JSONL file against schema and safety rules
python scripts/validate_dataset.py dataset/processed/train.jsonl

# Build leakage-safe train/validation/test splits
python scripts/prepare_dataset.py --input path/to/curated.jsonl --output-dir dataset/processed
```

---

## Medical Safety Notice

DentalAI is strictly an **educational and patient-assistance system**, not a replacement for a licensed dentist or physician. It must never diagnose conditions definitively, prescribe medications or dosages, recommend antibiotics, suggest unsafe home remedies, or discourage professional care. All clinical training datasets and final safety evaluations must be reviewed by qualified dental professionals before any patient-facing deployment.

## License & Model Notice

Review the base model terms for [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M) (**LFM Open License v1.0**) before commercial use.
