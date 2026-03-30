from __future__ import annotations
from typing import List, Dict, Any
import faiss

from .embedder import Embedder


def retrieve(
    query: str,
    index: faiss.Index,
    meta: Dict[str, Any],
    embedder: Embedder,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    q = embedder.encode([query])
    scores, ids = index.search(q, top_k)
    out = []
    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx < 0:
            continue
        ch = meta["chunks"][idx]
        out.append({
            "rank": len(out) + 1,
            "score": float(score),
            "doc_id": ch["doc_id"],
            "page": ch["page"],
            "chunk_id": ch["chunk_id"],
            "text": ch["text"],
        })
    return out