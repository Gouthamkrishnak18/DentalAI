"""Local model inference service for DentalAI (Phase 12/14).

Loads either a merged Hugging Face export or base model + LoRA adapter locally with
zero external AI API calls.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


class LocalModelService:
    """Local Transformers loader & generator (requires local weights / PyTorch)."""

    def __init__(self, model_path: str | Path, adapter_path: str | Path | None = None) -> None:
        self.model_path = str(model_path)
        self.adapter_path = str(adapter_path) if adapter_path else None
        self._model: Any = None
        self._tokenizer: Any = None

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

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
    ) -> tuple[str, float]:
        if not self.is_loaded:
            raise RuntimeError("Local model weights are not loaded.")
        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if getattr(self._tokenizer, "chat_template", None):
            inputs = self._tokenizer.apply_chat_template(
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
            inputs = self._tokenizer(prompt, return_tensors="pt")

        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=temperature > 0.0,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        text = self._tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()
        return text, round(ms, 2)
