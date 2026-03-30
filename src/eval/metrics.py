from __future__ import annotations
from typing import List, Dict, Any
import re


def hit_rate_at_k(hits: List[Dict[str, Any]], gold_doc_hint: str) -> float:
    if not gold_doc_hint:
        return 0.0
    for h in hits:
        if gold_doc_hint.lower() in h["doc_id"].lower():
            return 1.0
    return 0.0


def precision_at_k(hits: List[Dict[str, Any]], gold_doc_hint: str) -> float:
    if not hits or not gold_doc_hint:
        return 0.0
    rel = sum(1 for h in hits if gold_doc_hint.lower() in h["doc_id"].lower())
    return rel / len(hits)


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer))


def refusal(answer: str) -> bool:
    return "ไม่พบข้อมูลในเอกสารที่ให้มา" in answer


def faithfulness_proxy(answer: str, contexts: str) -> float:
    """
    proxy แบบง่าย: วัดสัดส่วน token ในคำตอบที่มีอยู่ใน context
    (ไม่ใช่ metric วิจัยแท้ ๆ แต่ใช้เป็น baseline + เขียนรายงานได้ว่าเป็น heuristic)
    """
    a = re.findall(r"\w+", answer.lower())
    c = set(re.findall(r"\w+", contexts.lower()))
    if not a:
        return 0.0
    hit = sum(1 for t in a if t in c)
    return hit / len(a)