"""Run reproducible baseline or fine-tuned evaluations for DentalAI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import aggregate_metrics, score_prediction


def load_test_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def generate_response(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 384,
    temperature: float = 0.1,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
) -> tuple[str, float]:
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if getattr(tokenizer, "chat_template", None):
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    else:
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt")

    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    latency_ms = (time.perf_counter() - start) * 1000.0
    decoded = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
    return decoded, latency_ms


def evaluate_model(
    model_id: str,
    adapter_dir: Path | None,
    test_cases_path: Path,
    model_config_path: Path,
    eval_config_path: Path,
    output_path: Path,
    label: str,
    limit: int | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load(eval_config_path.read_text(encoding="utf-8"))["evaluation"]
    system_prompt = model_cfg["system_prompt"]

    cases = load_test_cases(test_cases_path)
    if limit is not None:
        cases = cases[:limit]

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir) if adapter_dir else model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    predictions: list[dict[str, Any]] = []
    scored: list[dict[str, Any]] = []

    for case in cases:
        resp, latency_ms = generate_response(
            model=model,
            tokenizer=tokenizer,
            system_prompt=system_prompt,
            user_prompt=case["user"],
            max_new_tokens=int(eval_cfg["max_new_tokens"]),
            temperature=float(eval_cfg["temperature"]),
            top_p=float(eval_cfg["top_p"]),
            repetition_penalty=float(eval_cfg["repetition_penalty"]),
        )
        score = score_prediction(case, resp, latency_ms=latency_ms)
        scored.append(score)
        predictions.append({"id": case["id"], "user": case["user"], "response": resp, "score": score})

    report = {
        "label": label,
        "model_id": model_id,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "test_cases_file": str(test_cases_path),
        "metrics": aggregate_metrics(scored),
        "predictions": predictions,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation '{label}' saved to {output_path}")
    print(json.dumps(report["metrics"], indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate base or fine-tuned DentalAI model.")
    parser.add_argument("--model-id", default="LiquidAI/LFM2.5-230M")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--test-cases", type=Path, default=Path("evaluation/test_cases.jsonl"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_config.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/evaluation_config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="evaluation_run")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    evaluate_model(
        model_id=args.model_id,
        adapter_dir=args.adapter_dir,
        test_cases_path=args.test_cases,
        model_config_path=args.model_config,
        eval_config_path=args.eval_config,
        output_path=args.output,
        label=args.label,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
