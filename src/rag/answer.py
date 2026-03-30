# src/rag/answer.py
from __future__ import annotations
from typing import List, Dict, Any, Optional
import re
import unicodedata

from src.llm.hf_client import HFLLM

SYSTEM_POLICY = """คุณคือผู้ช่วย RAG ที่เข้มงวด
กติกา:
1) ตอบได้เฉพาะจาก CONTEXT เท่านั้น
2) ต้องใส่ citation เป็น [1], [2]... ตามชิ้น context ที่ใช้
3) ถ้า CONTEXT ไม่พอ ให้ตอบว่า "ไม่พบข้อมูลในเอกสารที่ให้มา" และบอกสั้น ๆ ว่าขาดอะไร
4) ตอบภาษาเดียวกับคำถาม
"""

# --- LLM singleton ---
_llm_singleton = HFLLM(model_name="Qwen/Qwen2.5-3B-Instruct")


# ---------- helpers ----------
def _normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "")
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    return t


def format_context(hits: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[{i}] ({h['doc_id']} p.{h['page']})\n{h['text']}")
    return "\n\n".join(blocks)


def should_refuse(hits: List[Dict[str, Any]], min_score: float = 0.20) -> bool:
    if not hits:
        return True
    return max(h.get("score", 0.0) for h in hits) < min_score


# ---------- detectors ----------
def _looks_like_score_question(q: str) -> bool:
    q = (q or "").lower()
    keywords = ["สัดส่วน", "เปอร์เซ็น", "เปอร์เซน", "เกณฑ์คะแนน", "rubric", "grading", "weight", "percentage"]
    return any(k in q for k in keywords)


def _looks_like_total_score_question(q: str) -> bool:
    q = (q or "").lower()
    # คำถามแนว "รวมทั้งหมด", "รวมกัน", "ทั้งหมดกี่เปอร์เซ็นต์"
    return (("รวม" in q) or ("ทั้งหมด" in q)) and ("เปอร์" in q or "percent" in q or "%" in q)


# ---------- rule-based extractors ----------
def extract_score_breakdown(hits: List[Dict[str, Any]]) -> Optional[str]:
    """
    พยายามดึงรายการ 'หัวข้อ — xx%' จากข้อความใน hits
    รองรับกรณีที่หัวข้ออยู่บรรทัดหนึ่ง แล้ว % อยู่บรรทัดถัดไป (แบบในรูปคุณ)
    """
    if not hits:
        return None

    text = _normalize_text("\n".join(h.get("text", "") for h in hits))

    # เก็บ % ทั้งหมดก่อน
    # แต่เราจะพยายามจับคู่กับ "บรรทัดก่อนหน้า" ถ้าบรรทัดนั้นดูเหมือนหัวข้อ
    lines = [ln.strip() for ln in text.splitlines()]
    pairs: List[tuple[str, int]] = []

    def is_title(s: str) -> bool:
        # เงื่อนไขหัวข้อแบบง่าย: ไม่สั้นเกิน, ไม่มีแต่ตัวเลข
        if not s or len(s) < 2:
            return False
        if re.fullmatch(r"[0-9]+", s):
            return False
        # กันบรรทัดที่เป็นประโยคยาวมาก
        if len(s) > 80:
            return False
        return True

    for i, ln in enumerate(lines):
        m = re.search(r"([0-9]{1,3})\s*%", ln)
        if not m:
            continue
        pct = int(m.group(1))
        if not (0 < pct <= 100):
            continue

        # เอาหัวข้อจากบรรทัดเดียวกันก่อน
        m2 = re.search(r"(.{2,80}?)[\s—:-]*([0-9]{1,3})\s*%", ln)
        if m2:
            title = m2.group(1).strip(" -—:\t")
            if is_title(title):
                pairs.append((title, pct))
                continue

        # ถ้า % อยู่โดด ๆ ให้ดูบรรทัดก่อนหน้าเป็นหัวข้อ
        if i > 0 and is_title(lines[i - 1]):
            pairs.append((lines[i - 1], pct))

    # ลบซ้ำ
    seen = set()
    cleaned = []
    for t, p in pairs:
        key = (t, p)
        if key not in seen:
            seen.add(key)
            cleaned.append((t, p))

    if len(cleaned) < 3:
        return None

    out = "\n".join([f"{t} — {p}%" for t, p in cleaned])
    return out + " [1]"


def extract_total_percentage(hits: List[Dict[str, Any]]) -> Optional[str]:
    """
    รวมเปอร์เซ็นต์แบบ deterministic จาก context
    (ดึง % ทุกตัวที่เจอใน hits)
    """
    if not hits:
        return None
    text = _normalize_text("\n".join(h.get("text", "") for h in hits))
    pcts = [int(x) for x in re.findall(r"([0-9]{1,3})\s*%", text)]
    pcts = [p for p in pcts if 0 < p <= 100]

    # ต้องเจอหลายค่าพอสมควร ไม่งั้นไม่มั่นใจ
    if len(pcts) < 3:
        return None

    total = sum(pcts)
    return f"รวมทั้งหมด = {total}% [1]"


# ---------- main answering ----------
def llm_grounded_answer(question: str, hits: List[Dict[str, Any]], min_score: float = 0.20) -> str:
    # ถ้าไม่มีหลักฐาน → ปฏิเสธ (กันมั่ว)
    if should_refuse(hits, min_score=min_score):
        return "ไม่พบข้อมูลในเอกสารที่ให้มา"

    # คำถามรวมทั้งหมด → rule-based sum
    if _looks_like_total_score_question(question):
        total = extract_total_percentage(hits)
        if total:
            return total

    # คำถามสัดส่วน/เปอร์เซ็นต์ → rule-based breakdown
    if _looks_like_score_question(question):
        extracted = extract_score_breakdown(hits)
        if extracted:
            return extracted

    # ตอบอย่างอื่น → LLM grounded
    ctx = format_context(hits)

    system = (
        SYSTEM_POLICY
        + "\n\nข้อกำหนดรูปแบบคำตอบ (สำคัญ):\n"
          "1) ตอบสั้น กระชับ (ไม่เกิน 6 บรรทัด ถ้าไม่จำเป็น)\n"
          "2) ถ้าเป็นรายการ ให้ตอบเป็น bullet หรือบรรทัดละ 1 รายการ\n"
          "3) ทุกข้อความที่อ้างจากเอกสารต้องมี citation เช่น [1] [2]\n"
          "4) ห้ามเดา/ห้ามเติมข้อมูลนอก CONTEXT\n"
    )

    user = (
        "CONTEXT:\n"
        f"{ctx}\n\n"
        "QUESTION:\n"
        f"{question}\n\n"
        "ตอบให้เป็นภาษาเดียวกับคำถาม และอ้างอิงจาก CONTEXT เท่านั้น:"
    )

    return _llm_singleton.generate(system=system, user=user)