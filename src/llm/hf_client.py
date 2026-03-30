# src/llm/hf_client.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from peft import PeftModel
import os
import re
import unicodedata

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


# same Thai repair map (กันหลุดแปลกๆ)
_THAI_REPLACEMENTS = {
    "": "่",
    "": "้",
    "": "๊",
    "": "๋",
    "": "ี",
    "": "ิ",
    "": "ึ",
    "": "ื",
    "": "็",
    "": "์",
    "": "ั",
    "": "ํ",
}


def _clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "")
    for bad, good in _THAI_REPLACEMENTS.items():
        t = t.replace(bad, good)
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    return t.strip()


@dataclass
class HFLLM:
    model_name: str = "Qwen-3B"
    max_new_tokens: int = 220
    temperature: float = 0.2
    top_p: float = 0.9

    _tokenizer: Optional[AutoTokenizer] = None
    _model: Optional[AutoModelForCausalLM] = None

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)

        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        # 🔥 โหลด LoRA adapter ถ้ามี
        adapter_path = "outputs/qlora_policy_adapter"
        if os.path.isdir(adapter_path):
            print("🔁 Loading LoRA adapter...")
            self._model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            self._model = base_model

        self._model.eval()

    def generate(self, system: str, user: str) -> str:
        self.load()

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        # Qwen Instruct supports chat template
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.temperature > 0),
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=1.05,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        text = self._tokenizer.decode(out[0], skip_special_tokens=True)
        # remove the prompt part if it echoes
        if "assistant" in text.lower():
            # best-effort: keep last chunk
            text = text.splitlines()[-1]
        return _clean_text(text)