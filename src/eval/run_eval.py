# src/eval/run_eval.py
import json
from pathlib import Path
from tqdm import tqdm

from src.hybrid.router import decide_mode
from src.rag.index import load_index
from src.rag.embedder import Embedder
from src.rag.retrieve import retrieve
from src.llm.chat import llm_general_answer
from src.rag.answer import llm_grounded_answer

DATA_DIR = Path("data/eval")
REPORT_PATH = Path("reports/hybrid_eval_results.json")


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def infer_expected_mode(item: dict) -> str:
    """
    Backward/forward compatible:
    - prefer expected_mode if provided
    - else infer from 'type' field: doc -> rag, world -> llm
    """
    if "expected_mode" in item and item["expected_mode"]:
        return item["expected_mode"]

    t = (item.get("type") or "").strip().lower()
    if t == "doc":
        return "rag"
    if t == "world":
        return "llm"

    # default: treat unknown as world (LLM)
    return "llm"


def evaluate(
    dataset_path: Path,
    emb_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    min_score: float = 0.30,
    top_k: int = 5,
):
    data = load_jsonl(dataset_path)

    index, meta = load_index("indexes")
    embedder = Embedder(emb_model)

    total = len(data)
    correct_routing = 0

    rag_count = 0
    rag_with_citation = 0

    llm_count = 0
    llm_with_fake_citation = 0

    for item in tqdm(data, desc=dataset_path.name):
        question = item["question"]
        expected_mode = infer_expected_mode(item)

        # retrieve (for auto router)
        hits_raw = retrieve(question, index, meta, embedder, top_k=top_k)
        hits = [h for h in hits_raw if h["score"] >= min_score]

        final_mode, _ = decide_mode(question, hits, min_score=min_score, ui_mode="auto")

        if final_mode == expected_mode:
            correct_routing += 1

        # Generate answer according to final_mode (so we can measure citations)
        if final_mode == "rag":
            rag_count += 1
            ans = llm_grounded_answer(question, hits, min_score=min_score)
            if "[" in ans and "]" in ans:
                rag_with_citation += 1
        else:
            llm_count += 1
            ans = llm_general_answer(question)
            # fake citation check (should be 0)
            if "[" in ans and "]" in ans:
                llm_with_fake_citation += 1

    return {
        "total": total,
        "routing_accuracy": (correct_routing / total) if total else 0.0,
        "rag_count": rag_count,
        "citation_rate_on_rag": (rag_with_citation / rag_count) if rag_count else 0.0,
        "llm_count": llm_count,
        "fake_citation_rate_on_llm": (llm_with_fake_citation / llm_count) if llm_count else 0.0,
    }


def main():
    results = {
        "doc_set": evaluate(DATA_DIR / "qa_doc.jsonl"),
        "world_set": evaluate(DATA_DIR / "qa_world.jsonl"),
    }

    REPORT_PATH.parent.mkdir(exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved report -> {REPORT_PATH.as_posix()}")


if __name__ == "__main__":
    main()