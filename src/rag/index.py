from __future__ import annotations
from typing import List, Dict, Any, Tuple
import os
import json
import faiss

from .ingest import Chunk
from .embedder import Embedder


def build_faiss_index(chunks: List[Chunk], embedder: Embedder) -> Tuple[faiss.Index, Dict[str, Any]]:
    texts = [c.text for c in chunks]
    embs = embedder.encode(texts)
    dim = embs.shape[1]

    index = faiss.IndexFlatIP(dim)  # cosine via normalized embeddings
    index.add(embs)

    meta = {
        "dim": dim,
        "count": len(chunks),
        "chunks": [
            {"doc_id": c.doc_id, "page": c.page, "chunk_id": c.chunk_id, "text": c.text}
            for c in chunks
        ],
    }
    return index, meta


def save_index(index: faiss.Index, meta: Dict[str, Any], out_dir: str = "indexes") -> None:
    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_index(out_dir: str = "indexes") -> Tuple[faiss.Index, Dict[str, Any]]:
    index = faiss.read_index(os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta