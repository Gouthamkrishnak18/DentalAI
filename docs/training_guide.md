# DentalAI Google Colab Training Guide

## 1. Prerequisites

- Google account with Google Drive storage for `DentalAI_Models/`.
- Google Colab GPU runtime (**Runtime → Change runtime type → T4 GPU**, L4, or A100).
- GitHub access to the `DentalAI` repository (for private repos, store a read-only fine-grained PAT in Colab Secrets as `GITHUB_TOKEN`).
- Validated JSONL files uploaded to `/content/drive/MyDrive/DentalAI_Models/datasets/` (or prepared via `DentalAI_Dataset_Preparation.ipynb`).

## 2. Notebook Execution Order

1. **`notebooks/DentalAI_Dataset_Preparation.ipynb`** — Curate, validate, deduplicate, and create leakage-free `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `dataset_manifest.json`.
2. **`notebooks/DentalAI_Colab_Training.ipynb`** — Execute all 17 ordered cells: hardware check, Drive mount, repo clone, dependency installation, config loading, dataset loading/validation, base model check & baseline inference, LoRA setup, SFT training, Drive checkpointing, adapter saving, evaluation, export, and final report.
3. **`notebooks/DentalAI_Model_Evaluation.ipynb`** — Compare `LiquidAI/LFM2.5-230M` (and optionally `LiquidAI/LFM2.5-230M-Base`) against the fine-tuned adapter on the held-out evaluation benchmark.
4. **`notebooks/DentalAI_Inference_Testing.ipynb`** — Interactively test patient prompts, symptom queries, clinic fallback honesty, and emergency red-flag responses.

## 3. Starting Hyperparameters (`configs/training_config.yaml`)

- Model: `LiquidAI/LFM2.5-230M`
- Quantization: `load_in_4bit: false` (bf16/fp16 fits comfortably on T4 since 230M ≈ 460 MB)
- LoRA: `r=8`, `lora_alpha=16`, `lora_dropout=0.0`
- Verified target modules: `q_proj`, `k_proj`, `v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`
- Epochs: `3` (starting range 2–3), `learning_rate: 1e-4`
- Batch size: `2`, gradient accumulation: `4` (effective batch size `8`)
- Max sequence length: `1024`
- Loss: response-only loss (`train_on_responses_only` on `<|im_start|>assistant\n`) when supported by backend

## 4. Resuming Interrupted Runs

Set `RESUME_TRAINING = True` in Cell 12 of `DentalAI_Colab_Training.ipynb` (or run `python scripts/train.py --config configs/training_config.yaml --resume`). Checkpoints live under `/content/drive/MyDrive/DentalAI_Models/checkpoints/<experiment_name>/`.

## 5. Versioning Rules

- Never overwrite a previously successful experiment directory (`TRAINING_COMPLETE.json` guard).
- Increment `experiment.name` (e.g., `dentalai_v001` → `dentalai_v002` → `dentalai_v003`) for each new run.
