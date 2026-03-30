# src/rag/ingest.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict
import os
import re
import unicodedata

import fitz  # PyMuPDF

from .chunking import chunk_text


@dataclass
class Chunk:
    doc_id: str
    page: int
    chunk_id: int
    text: str


# Thai legacy glyph repairs (common from some PDF embedded fonts)
_THAI_REPLACEMENTS = {
    "": "่",
    "": "้",
    "": "๊",  # sometimes appears
    "": "๋",  # sometimes appears
    "": "ี",
    "": "ิ",
    "": "ึ",
    "": "ื",
    "": "็",
    "": "์",
    "": "ั",
    "": "ํ",  # Nikhahit (rare)
    # Add more if you ever see new weird glyphs
}


def _normalize_text(t: str) -> str:
    """
    Normalize extracted PDF text for Thai/EN:
    - Unicode NFKC
    - Repair legacy glyphs (  ...)
    - Remove control chars
    - Normalize spaces/newlines
    """
    if not t:
        return ""

    # 1) Unicode normalization
    t = unicodedata.normalize("NFKC", t)

    # 2) Repair weird Thai glyphs
    for bad, good in _THAI_REPLACEMENTS.items():
        t = t.replace(bad, good)

    # 3) Replace NBSP
    t = t.replace("\u00a0", " ")

    # 4) Remove non-printable control chars except \n and \t
    t = "".join(ch for ch in t if (ch == "\n" or ch == "\t" or ch >= " "))

    # 5) Normalize whitespace
    t = re.sub(r"[ \t]+", " ", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\n{3,}", "\n\n", t)

    return t.strip()


def read_pdf_pages(path: str) -> List[Dict]:
    """
    Read PDF page-by-page using PyMuPDF.
    Returns: [{"page": 1, "text": "..."}, ...]
    """
    pages: List[Dict] = []
    doc = fitz.open(path)
    for i in range(len(doc)):
        # "text" gives reading-order-ish text; good for typical documents
        txt = doc[i].get_text("text") or ""
        pages.append({"page": i + 1, "text": _normalize_text(txt)})
    return pages


def ingest_docs_from_folder(folder: str, chunk_size: int = 900, overlap: int = 140) -> List[Chunk]:
    """
    Read all PDFs in folder -> split into chunks -> return list[Chunk]
    """
    out: List[Chunk] = []
    if not os.path.isdir(folder):
        return out

    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith(".pdf"):
            continue

        path = os.path.join(folder, fn)
        doc_id = fn

        pages = read_pdf_pages(path)
        for pg in pages:
            if not pg["text"]:
                continue

            chunks = chunk_text(pg["text"], chunk_size=chunk_size, overlap=overlap)
            for k, ch in enumerate(chunks):
                ch = _normalize_text(ch)
                if not ch:
                    continue
                out.append(
                    Chunk(
                        doc_id=doc_id,
                        page=int(pg["page"]),
                        chunk_id=k,
                        text=ch,
                    )
                )

    return out