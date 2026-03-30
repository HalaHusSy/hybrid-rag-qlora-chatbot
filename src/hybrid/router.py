from __future__ import annotations
from typing import Any, Dict, List, Tuple
import re

STOPWORDS = {
    "คือ", "อะไร", "ไหม", "มั้ย", "อย่างไร", "ทำไม", "ได้ไหม", "ขอ", "ช่วย", "อธิบาย",
    "the", "is", "are", "a", "an", "what", "why", "how", "to", "of", "in", "on", "for",
}

def _tokens(s: str):
    s = (s or "").lower()
    s = re.sub(r"[\W_]+", " ", s, flags=re.UNICODE)
    return [t for t in s.split() if t and t not in STOPWORDS]

def _overlap_ratio(q: str, p: str) -> float:
    qt = set(_tokens(q))
    if not qt:
        return 0.0
    pt = set(_tokens(p))
    return len(qt & pt) / max(1, len(qt))

def decide_mode(
    question: str,
    hits: List[Dict[str, Any]],
    min_score: float,
    ui_mode: str,
    hi_score: float = 0.58,
    overlap_threshold: float = 0.12,
) -> Tuple[str, Dict[str, Any]]:

    q = (question or "").strip().lower()

    # 1) UI override
    if ui_mode == "rag":
        return "rag", {"reason": "forced_by_ui"}
    if ui_mode == "llm":
        return "llm", {"reason": "forced_by_ui"}

    # 2) doc intent
    doc_keywords = [
        "ในเอกสาร", "จากเอกสาร", "citation", "pdf",
        "chapter", "บทที่", "page", "หน้า"
    ]
    if any(k in q for k in doc_keywords):
        return "rag", {"reason": "doc_intent"}

    # 3) no hits
    if not hits:
        return "llm", {"reason": "no_hits"}

    # 4) score stats
    top_hit = max(hits, key=lambda h: float(h.get("score", 0.0)))
    top_score = float(top_hit.get("score", 0.0))
    overlap = _overlap_ratio(question, top_hit.get("text", ""))

    if top_score < min_score:
        return "llm", {"reason": "score<threshold", "top_score": top_score}

    # strong evidence
    if top_score >= hi_score:
        return "rag", {"reason": "high_score", "top_score": top_score}

    # moderate evidence with semantic overlap
    if overlap >= overlap_threshold:
        return "rag", {
            "reason": "moderate_score+overlap",
            "top_score": top_score,
            "overlap": overlap,
        }

    return "llm", {
        "reason": "default_llm",
        "top_score": top_score,
        "overlap": overlap,
    }