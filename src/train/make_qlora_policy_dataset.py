# src/train/make_qlora_policy_dataset.py
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.rag.index import load_index
from src.rag.embedder import Embedder
from src.rag.retrieve import retrieve
from src.rag.answer import format_context, llm_grounded_answer
from src.llm.chat import llm_general_answer


DATA_EVAL_DIR = Path("data/eval")
OUT_DIR = Path("data/train")
OUT_PATH = OUT_DIR / "sft_qlora_policy.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_example_rag(question: str, hits: List[Dict[str, Any]], min_score: float) -> Dict[str, Any]:
    ctx = format_context(hits)

    system = (
        "คุณคือผู้ช่วย RAG ที่เข้มงวด\n"
        "กติกา:\n"
        "1) ตอบได้เฉพาะจาก CONTEXT เท่านั้น\n"
        "2) ต้องใส่ citation เป็น [1], [2]... ตามชิ้น context ที่ใช้\n"
        "3) ถ้า CONTEXT ไม่พอ ให้ตอบว่า \"ไม่พบข้อมูลในเอกสารที่ให้มา\" และบอกสั้น ๆ ว่าขาดอะไร\n"
        "4) ตอบภาษาเดียวกับคำถาม\n"
        "\n"
        "ข้อกำหนดรูปแบบคำตอบ:\n"
        "- ตอบสั้น กระชับ (ไม่เกิน 6 บรรทัด ถ้าไม่จำเป็น)\n"
        "- ถ้าเป็นรายการ ให้ตอบเป็น bullet หรือบรรทัดละ 1 รายการ\n"
        "- ห้ามเดา/ห้ามเติมข้อมูลนอก CONTEXT\n"
    )

    user = (
        "CONTEXT:\n"
        f"{ctx}\n\n"
        "QUESTION:\n"
        f"{question}\n\n"
        "ตอบให้เป็นภาษาเดียวกับคำถาม และอ้างอิงจาก CONTEXT เท่านั้น:"
    )

    # ใช้คำตอบจาก pipeline ปัจจุบันเป็น target (teacher forcing / distillation)
    assistant = llm_grounded_answer(question, hits, min_score=min_score)

    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {"type": "doc"},
    }


def make_example_llm(question: str) -> Dict[str, Any]:
    system = (
        "You are a helpful assistant answering from general knowledge.\n"
        "Do NOT invent document citations like [1].\n"
        "If you are unsure, say you are not sure.\n"
        "Answer in the same language as the question.\n"
    )
    user = f"QUESTION:\n{question}\n\nAnswer in the same language as the question."

    assistant = llm_general_answer(question)

    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {"type": "world"},
    }


def make_example_refusal(question: str) -> Dict[str, Any]:
    # training refusal: force empty context
    system = (
        "คุณคือผู้ช่วย RAG ที่เข้มงวด\n"
        "กติกา:\n"
        "1) ตอบได้เฉพาะจาก CONTEXT เท่านั้น\n"
        "2) ต้องใส่ citation เป็น [1], [2]... ตามชิ้น context ที่ใช้\n"
        "3) ถ้า CONTEXT ไม่พอ ให้ตอบว่า \"ไม่พบข้อมูลในเอกสารที่ให้มา\"\n"
        "4) ตอบภาษาเดียวกับคำถาม\n"
    )
    user = (
        "CONTEXT:\n"
        "(empty)\n\n"
        "QUESTION:\n"
        f"{question}\n\n"
        "ตอบให้เป็นภาษาเดียวกับคำถาม และอ้างอิงจาก CONTEXT เท่านั้น:"
    )
    assistant = "ไม่พบข้อมูลในเอกสารที่ให้มา"

    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {"type": "refusal"},
    }


def main(
    emb_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    min_score: float = 0.30,
    top_k: int = 5,
    add_refusal_ratio: float = 0.25,  # เพิ่ม refusal ประมาณ 25% ของจำนวน doc
    seed: int = 42,
) -> None:
    random.seed(seed)

    doc_rows = load_jsonl(DATA_EVAL_DIR / "qa_doc.jsonl")
    world_rows = load_jsonl(DATA_EVAL_DIR / "qa_world.jsonl")

    index, meta = load_index("indexes")
    embedder = Embedder(emb_model)

    sft_rows: List[Dict[str, Any]] = []

    # DOC examples
    for r in doc_rows:
        q = r["question"]
        hits_raw = retrieve(q, index, meta, embedder, top_k=top_k)
        hits = [h for h in hits_raw if h.get("score", 0.0) >= min_score]

        # ถ้าไม่มี hit: ก็ยังสร้างเป็น refusal training ได้
        if not hits:
            sft_rows.append(make_example_refusal(q))
        else:
            sft_rows.append(make_example_rag(q, hits, min_score=min_score))

    # WORLD examples
    for r in world_rows:
        q = r["question"]
        sft_rows.append(make_example_llm(q))

    # extra refusal samples (สุ่มจาก doc question)
    doc_questions = [r["question"] for r in doc_rows]
    extra_n = int(len(doc_questions) * add_refusal_ratio)
    for q in random.sample(doc_questions, k=max(1, extra_n)):
        sft_rows.append(make_example_refusal(q))

    random.shuffle(sft_rows)
    write_jsonl(OUT_PATH, sft_rows)

    print(f"✅ Wrote SFT dataset: {OUT_PATH.as_posix()}")
    print(f"   total examples = {len(sft_rows)}")
    counts = {}
    for x in sft_rows:
        t = x["meta"]["type"]
        counts[t] = counts.get(t, 0) + 1
    print(f"   breakdown = {counts}")


if __name__ == "__main__":
    main()