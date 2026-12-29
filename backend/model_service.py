"""Local model inference service for DentalAI (Phase 12/14).

Loads either a merged Hugging Face export or base model + LoRA adapter locally with
zero external AI API calls.
"""

from __future__ import annotations

from pathlib import Path


class LocalModelService:
    """Stub-free local Transformers loader; requires trained local weights in Phase 12+."""

    def __init__(self, model_path: str | Path, adapter_path: str | Path | None = None) -> None:
        self.model_path = str(model_path)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self._model = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        tok_src = self.adapter_path or self.model_path
        self._tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            device_map="auto",
        )
        if self.adapter_path:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()
