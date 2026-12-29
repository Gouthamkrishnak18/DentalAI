"""LoRA Supervised Fine-Tuning (SFT) script for DentalAI (LiquidAI/LFM2.5-230M).

Designed to run in Google Colab (GPU) via DentalAI_Colab_Training.ipynb or CLI.
Supports Unsloth as the primary backend with a clean Transformers + PEFT + TRL fallback.
Never overwrites an existing completed experiment directory automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def resolve_lora_targets(model: Any, candidate_modules: list[str]) -> list[str]:
    """Verify which candidate LoRA module suffixes actually exist in the loaded model."""
    import torch.nn as nn

    found_leaf_names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            found_leaf_names.add(name.split(".")[-1])

    matched = [m for m in candidate_modules if m in found_leaf_names]
    if not matched:
        raise RuntimeError(
            f"None of the candidate LoRA target modules {candidate_modules} were found "
            f"in model linear/conv1d layers: {sorted(found_leaf_names)}"
        )
    return matched


def format_examples_with_chat_template(dataset: Any, tokenizer: Any) -> Any:
    """Format JSONL {system, user, assistant} records using the model's official chat template."""

    def _format(example: dict[str, Any]) -> dict[str, str]:
        messages = [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["user"]},
            {"role": "assistant", "content": example["assistant"]},
        ]
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            # Explicit LFM2.5 ChatML fallback only if tokenizer lacks chat_template
            text = (
                f"<|im_start|>system\n{example['system']}<|im_end|>\n"
                f"<|im_start|>user\n{example['user']}<|im_end|>\n"
                f"<|im_start|>assistant\n{example['assistant']}<|im_end|>\n"
            )
        return {"text": text}

    return dataset.map(_format, remove_columns=dataset.column_names)


def resolve_experiment_dir(drive_root: Path, experiment_name: str, resume: bool) -> Path:
    exp_dir = drive_root / "experiments" / experiment_name
    final_marker = exp_dir / "TRAINING_COMPLETE.json"
    if final_marker.exists() and not resume:
        raise FileExistsError(
            f"Experiment '{exp_dir}' is already completed. "
            "Pick a new experiment name to avoid overwriting a successful version."
        )
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def find_latest_checkpoint(checkpoint_dir: Path) -> str | None:
    if not checkpoint_dir.exists():
        return None
    ckpts = sorted(
        (p for p in checkpoint_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(ckpts[-1]) if ckpts else None


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    backend_pref: str,
    lora_cfg: dict[str, Any],
) -> tuple[Any, Any, str, list[str]]:
    import torch

    model_id = model_cfg["model_id"]
    max_seq_len = int(model_cfg["max_seq_length"])
    load_in_4bit = bool(model_cfg.get("load_in_4bit", False))
    dtype_cfg = model_cfg.get("dtype", "auto")
    if dtype_cfg == "auto":
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    elif dtype_cfg == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float16

    use_unsloth = backend_pref in {"auto", "unsloth"}
    if use_unsloth:
        try:
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_len,
                dtype=torch_dtype,
                load_in_4bit=load_in_4bit,
            )
            verified_targets = resolve_lora_targets(model, lora_cfg["target_modules"])
            model = FastLanguageModel.get_peft_model(
                model,
                r=int(lora_cfg["r"]),
                lora_alpha=int(lora_cfg["lora_alpha"]),
                lora_dropout=float(lora_cfg["lora_dropout"]),
                bias=lora_cfg.get("bias", "none"),
                target_modules=verified_targets,
                use_gradient_checkpointing="unsloth",
            )
            return model, tokenizer, "unsloth", verified_targets
        except Exception as exc:
            if backend_pref == "unsloth":
                raise
            print(f"[WARN] Unsloth unavailable/incompatible ({exc}); falling back to Transformers + PEFT.")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_cfg.get("revision", "main"),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {
        "revision": model_cfg.get("revision", "main"),
        "torch_dtype": torch_dtype,
        "device_map": "auto",
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", False)),
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False
    verified_targets = resolve_lora_targets(model, lora_cfg["target_modules"])
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=verified_targets,
    )
    model = get_peft_model(model, peft_config)
    return model, tokenizer, "transformers_peft", verified_targets


def run_training(config_path: Path, resume: bool = False) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    cfg = load_yaml(config_path)
    exp_cfg = cfg["experiment"]
    model_cfg = cfg["model"]
    backend_cfg = cfg["backend"]
    lora_cfg = cfg["lora"]
    tr_cfg = cfg["training"]
    ds_cfg = cfg["dataset"]

    drive_root = Path(exp_cfg["drive_root"])
    exp_name = exp_cfg["name"]
    exp_dir = resolve_experiment_dir(drive_root, exp_name, resume=resume)
    ckpt_dir = drive_root / "checkpoints" / exp_name
    adapter_dir = drive_root / "adapters" / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(ds_cfg["train_file"])
    val_path = Path(ds_cfg["validation_file"])
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Training/validation JSONL not found: train={train_path}, val={val_path}. "
            "Run scripts/prepare_dataset.py first."
        )

    raw_train = load_dataset("json", data_files=str(train_path), split="train")
    raw_val = load_dataset("json", data_files=str(val_path), split="train")

    model, tokenizer, active_backend, verified_targets = load_model_and_tokenizer(
        model_cfg=model_cfg,
        backend_pref=backend_cfg.get("trainer_backend", "auto"),
        lora_cfg=lora_cfg,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = format_examples_with_chat_template(raw_train, tokenizer)
    val_ds = format_examples_with_chat_template(raw_val, tokenizer)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    sft_args = SFTConfig(
        output_dir=str(ckpt_dir),
        num_train_epochs=float(tr_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(tr_cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(tr_cfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(tr_cfg["gradient_accumulation_steps"]),
        learning_rate=float(tr_cfg["learning_rate"]),
        lr_scheduler_type=str(tr_cfg["lr_scheduler_type"]),
        warmup_ratio=float(tr_cfg["warmup_ratio"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        max_grad_norm=float(tr_cfg["max_grad_norm"]),
        optim=str(tr_cfg["optim"]),
        logging_steps=int(tr_cfg["logging_steps"]),
        eval_strategy=str(tr_cfg["eval_strategy"]),
        eval_steps=int(tr_cfg["eval_steps"]),
        save_strategy=str(tr_cfg["save_strategy"]),
        save_steps=int(tr_cfg["save_steps"]),
        save_total_limit=int(tr_cfg["save_total_limit"]),
        load_best_model_at_end=bool(tr_cfg["load_best_model_at_end"]),
        metric_for_best_model=str(tr_cfg["metric_for_best_model"]),
        greater_is_better=bool(tr_cfg["greater_is_better"]),
        max_length=int(model_cfg["max_seq_length"]),
        dataset_text_field="text",
        packing=bool(tr_cfg.get("packing", False)),
        seed=int(exp_cfg["seed"]),
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        report_to=str(tr_cfg.get("report_to", "none")),
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
    )

    response_only_applied = False
    if backend_cfg.get("train_on_responses_only", True) and active_backend == "unsloth":
        try:
            from unsloth.chat_templates import train_on_responses_only

            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )
            response_only_applied = True
        except Exception as exc:
            print(f"[WARN] Could not enable train_on_responses_only ({exc}); using full SFT loss.")

    resume_ckpt = find_latest_checkpoint(ckpt_dir) if resume else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = time.time()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    duration_sec = round(time.time() - start_time, 2)
    eval_metrics = trainer.evaluate()

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    if adapter_dir.exists() and not resume:
        raise FileExistsError(f"Adapter directory already exists: {adapter_dir}")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "experiment_name": exp_name,
        "git_commit": get_git_commit(),
        "base_model_id": model_cfg["model_id"],
        "base_model_revision": model_cfg.get("revision", "main"),
        "dataset_version": ds_cfg.get("version", "unknown"),
        "train_sha256": sha256_file(train_path),
        "validation_sha256": sha256_file(val_path),
        "train_examples": len(train_ds),
        "validation_examples": len(val_ds),
        "trainer_backend": active_backend,
        "verified_lora_target_modules": verified_targets,
        "response_only_loss": response_only_applied,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": round(100.0 * trainable_params / max(total_params, 1), 4),
        "training_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "duration_seconds": duration_sec,
        "peak_vram_gb": peak_vram_gb,
        "adapter_dir": str(adapter_dir),
        "checkpoint_dir": str(ckpt_dir),
        "resumed_from": resume_ckpt,
        "config": cfg,
    }

    (exp_dir / "TRAINING_COMPLETE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (exp_dir / "trainer_log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
    )
    print(f"Training complete. Summary saved to {exp_dir / 'TRAINING_COMPLETE.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune LiquidAI/LFM2.5-230M with LoRA SFT.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training_config.yaml"),
        help="Path to training YAML config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest valid checkpoint in Drive checkpoints directory.",
    )
    args = parser.parse_args()
    run_training(args.config, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
