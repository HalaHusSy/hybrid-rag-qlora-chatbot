from __future__ import annotations
import json, os
from typing import List, Dict, Any

from src.rag.embedder import Embedder
from src.rag.index import load_index
from src.rag.retrieve import retrieve
from src.rag.answer import format_context


SYSTEM = "You are a strict RAG assistant. Use ONLY the CONTEXT. Always cite as [1],[2]... If not enough, say: ไม่พบข้อมูลในเอกสารที่ให้มา."


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_rows(qa_path: str, top_k: int, emb_model: str) -> List[Dict[str, Any]]:
    index, meta = load_index("indexes")
    embedder = Embedder(emb_model)

    qa = load_jsonl(qa_path)
    out = []
    for r in qa:
        q = r["question"]
        hits = retrieve(q, index, meta, embedder, top_k=top_k)
        ctx = format_context(hits)

        # training target:
        # - ถ้า answerable=true ให้ใช้ "gold_answer" ถ้ามี ไม่งั้นเว้นไว้ให้คุณเติมทีหลัง
        # - ถ้า answerable=false ให้ปฏิเสธ
        if r.get("answerable", False):
            target = r.get("gold_answer", "").strip()
            if not target:
                # คุณจะมาเติมเฉลยทีหลังได้ (แต่แนะนำให้ใส่ให้ครบก่อนเทรนจริง)
                target = "TODO: fill gold answer with citations like [1]."
        else:
            target = "ไม่พบข้อมูลในเอกสารที่ให้มา"

        out.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION:\n{q}"},
                {"role": "assistant", "content": target},
            ],
            "meta": {"id": r.get("id",""), "answerable": bool(r.get("answerable", False))}
        })
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="data/eval/qa_doc.jsonl")
    ap.add_argument("--qa_oos", default="data/eval/qa_world.jsonl")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--emb_model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--out", default="data/train/rag_aware.jsonl")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    rows = build_rows(args.qa, args.top_k, args.emb_model) + build_rows(args.qa_oos, args.top_k, args.emb_model)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ wrote {args.out} rows={len(rows)}")
    print("NOTE: เติม gold_answer ให้ครบก่อนเทรนจริง เพื่อผลลัพธ์ดีที่สุด")