# src/llm/chat.py
from __future__ import annotations

import re
from .hf_client import HFLLM

# NOTE:
# - ตั้ง model_name ให้ตรงกับที่คุณใช้จริง (ในเครื่อง/ใน HF)
_llm = HFLLM(model_name="Qwen-3B")

LLM_ONLY_SYSTEM = (
    "You are a helpful assistant.\n"
    "You are answering from general knowledge (not from any provided document).\n"
    "Do NOT invent document citations like [1], [2], etc.\n"
    "If you are unsure, say you are not sure.\n"
)

def llm_general_answer(question: str) -> str:
    """
    LLM-only path (no RAG).
    Returns answer with a clear label that it is general knowledge.
    """
    user = (
        "QUESTION:\n"
        f"{question}\n\n"
        "Answer in the same language as the question."
    )
    out = _llm.generate(system=LLM_ONLY_SYSTEM, user=user)

    # Safety: remove accidental fake citations like [1] that the model might output
    out = re.sub(r"\[\d+\]", "", out).strip()

    return f"(General knowledge)\n{out}"