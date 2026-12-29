"""Export a fine-tuned DentalAI LoRA adapter to merged HF weights and optional GGUF."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def export_model(
    base_model_id: str,
    adapter_dir: Path,
    output_dir: Path,
    export_gguf: bool = True,
    gguf_quantizations: list[str] | None = None,
    max_seq_length: int = 1024,
    overwrite: bool = False,
) -> dict[str, object]:
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Export directory '{output_dir}' already contains files. "
            "Use a new versioned path or pass --overwrite explicitly."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = output_dir / "merged_hf"
    gguf_dir = output_dir / "gguf"
    quants = gguf_quantizations or ["q4_k_m", "q8_0"]

    exported: dict[str, object] = {
        "base_model_id": base_model_id,
        "adapter_dir": str(adapter_dir),
        "merged_hf_dir": None,
        "gguf_exports": {},
    }

    # Try Unsloth merged & GGUF export first
    used_unsloth = False
    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=max_seq_length,
            load_in_4bit=False,
        )
        merged_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        exported["merged_hf_dir"] = str(merged_dir)
        used_unsloth = True

        if export_gguf:
            gguf_dir.mkdir(parents=True, exist_ok=True)
            for q in quants:
                try:
                    q_out = gguf_dir / q
                    model.save_pretrained_gguf(str(q_out), tokenizer, quantization_method=q)
                    exported["gguf_exports"][q] = {"status": "success", "path": str(q_out)}  # type: ignore[index]
                except Exception as exc:
                    exported["gguf_exports"][q] = {"status": "failed", "error": str(exc)}  # type: ignore[index]
    except Exception as exc:
        print(f"[WARN] Unsloth export path unavailable ({exc}); using PEFT merge_and_unload fallback.")

    if not used_unsloth:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=dtype,
            device_map="auto",
        )
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = peft_model.merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        exported["merged_hf_dir"] = str(merged_dir)
        if export_gguf:
            exported["gguf_exports"] = {
                "note": (
                    "Direct GGUF export via Unsloth was skipped. Convert merged_hf using "
                    "llama.cpp's convert_hf_to_gguf.py and llama-quantize if LFM2.5 support "
                    "is present in your llama.cpp build."
                )
            }

    manifest_path = output_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(f"Export finished. Manifest saved to {manifest_path}")
    return exported


def main() -> int:
    parser = argparse.ArgumentParser(description="Export DentalAI adapter to merged HF / GGUF.")
    parser.add_argument("--base-model", required=True, help="Base Hugging Face model ID.")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Saved LoRA adapter directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Versioned export directory.")
    parser.add_argument("--no-gguf", action="store_true", help="Skip GGUF export.")
    parser.add_argument(
        "--quant",
        nargs="+",
        default=["q4_k_m", "q8_0"],
        help="GGUF quantization methods (e.g., q4_k_m q8_0).",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    export_model(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        export_gguf=not args.no_gguf,
        gguf_quantizations=args.quant,
        max_seq_length=args.max_seq_length,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
