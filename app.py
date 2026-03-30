# app.py
import os
import gradio as gr

from src.rag.ingest import ingest_docs_from_folder
from src.rag.embedder import Embedder
from src.rag.index import build_faiss_index, save_index, load_index
from src.rag.retrieve import retrieve
from src.rag.answer import format_context, llm_grounded_answer

from src.hybrid.router import decide_mode
from src.llm.chat import llm_general_answer


APP_TITLE = "Hybrid Chatbot — PDF RAG + World Knowledge (Auto Router)"


def build_or_update_index(docs_folder: str, chunk_size: int, overlap: int, emb_model: str):
    if not os.path.isdir(docs_folder):
        return "❌ ไม่พบโฟลเดอร์ docs", None

    chunks = ingest_docs_from_folder(docs_folder, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return "❌ ไม่พบ PDF หรือไม่มีข้อความใน PDF", None

    embedder = Embedder(emb_model)
    index, meta = build_faiss_index(chunks, embedder)
    save_index(index, meta, out_dir="indexes")
    return f"✅ สร้าง index สำเร็จ: chunks={len(chunks)}", {"count": len(chunks), "model": emb_model}


def chat(question: str, mode: str, top_k: int, min_score: float, emb_model: str):
    if not question.strip():
        return "", "", ""

    # โหลด index
    index, meta = load_index("indexes")
    embedder = Embedder(emb_model)

    # 1) Retrieve (raw) ถ้าไม่ได้บังคับ LLM-only
    hits_raw = []
    if mode != "llm":
        hits_raw = retrieve(question, index, meta, embedder, top_k=top_k)

    # 2) ให้ router ตัดสินจาก hits_raw (ยังไม่กรอง)
    final_mode, route_dbg = decide_mode(
        question,
        hits_raw,
        min_score=min_score,
        ui_mode=mode,
    )

    # 3) Answer
    if final_mode == "llm":
        ans = llm_general_answer(question)
        ctx = ""
        hits = []  # เพื่อ debug panel
    else:
        # RAG mode: ค่อยกรองตาม min_score ทีหลัง
        hits = [h for h in hits_raw if h["score"] >= min_score]
        if not hits:
            return "ไม่พบข้อมูลในเอกสารที่ให้มา", "", f"[router] final_mode=rag | {route_dbg} | (no hits above threshold)"
        ctx = format_context(hits)
        ans = llm_grounded_answer(question, hits, min_score=min_score)

    # Debug panel
    debug_lines = [f"[router] final_mode={final_mode} | {route_dbg}"]
    for h in hits:
        debug_lines.append(
            f"- rank={h['rank']} score={h['score']:.3f} | {h['doc_id']} p.{h['page']} (chunk {h['chunk_id']})"
        )
    debug = "\n".join(debug_lines) if debug_lines else "(no hits)"

    return ans, ctx, debug


with gr.Blocks(title=APP_TITLE) as demo:
    gr.Markdown(
        f"# {APP_TITLE}\n"
        "**Modes:** auto (hybrid router) / rag (document-only) / llm (general knowledge)\n\n"
        "- RAG mode: ตอบจากเอกสาร + citation\n"
        "- LLM mode: ตอบจากความรู้ทั่วไป (ไม่อิงเอกสาร)\n"
    )

    with gr.Tab("1) Build Index"):
        docs_folder = gr.Textbox(value="data/docs", label="โฟลเดอร์ PDF")
        emb_model = gr.Textbox(
            value="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            label="Embedding model",
        )
        chunk_size = gr.Slider(300, 1400, value=900, step=50, label="chunk_size")
        overlap = gr.Slider(0, 300, value=140, step=10, label="overlap")
        btn_build = gr.Button("Build / Update Index")
        status = gr.Markdown()
        meta_out = gr.JSON(label="Index meta")
        btn_build.click(
            build_or_update_index,
            inputs=[docs_folder, chunk_size, overlap, emb_model],
            outputs=[status, meta_out],
        )

    with gr.Tab("2) Chat"):
        q = gr.Textbox(lines=3, label="Question (TH/EN/JP/DE)")

        mode = gr.Radio(
            choices=["auto", "rag", "llm"],
            value="auto",
            label="Mode",
        )

        top_k = gr.Slider(1, 10, value=5, step=1, label="top_k")
        min_score = gr.Slider(0.0, 0.6, value=0.30, step=0.01, label="min_score (refuse threshold)")
        emb_model2 = gr.Textbox(
            value="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            label="Embedding model (must match index)",
        )

        btn = gr.Button("Ask")
        ans = gr.Textbox(lines=6, label="Answer")
        ctx = gr.Textbox(lines=12, label="Retrieved Context (with [1]..[k])")
        dbg = gr.Textbox(lines=10, label="Debug (router + scores)")

        btn.click(chat, inputs=[q, mode, top_k, min_score, emb_model2], outputs=[ans, ctx, dbg])

demo.launch()