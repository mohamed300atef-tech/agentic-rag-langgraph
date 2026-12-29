"""Measure retrieval quality on a hand-written question set (no LLM needed).

Run:  PYTHONPATH=src python -m agentic_rag.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agentic_rag.corpus import load_chunks
from agentic_rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    chunks = load_chunks()
    retriever = HybridRetriever(chunks)
    questions = [json.loads(l) for l in (ROOT / "data" / "eval_questions.jsonl").read_text().splitlines() if l.strip()]
    results = {}
    for method in ("bm25", "tfidf", "hybrid"):
        hits1 = hits3 = rr = 0.0
        for item in questions:
            pages = [c.page for c in retriever.search(item["q"], k=10, method=method)]
            rank = pages.index(item["page"]) + 1 if item["page"] in pages else None
            hits1 += rank == 1
            hits3 += rank is not None and rank <= 3
            rr += 1 / rank if rank else 0
        n = len(questions)
        results[method] = {"hit@1": round(hits1 / n, 3), "hit@3": round(hits3 / n, 3), "MRR@10": round(rr / n, 3)}
        print(method, results[method])

    summary = {"chunks": len(chunks), "pages": len({c.page for c in chunks}), "questions": len(questions), "retrieval": results}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "retrieval_eval.json").write_text(json.dumps(summary, indent=2))

    labels = {"bm25": "BM25", "tfidf": "TF-IDF", "hybrid": "Hybrid (RRF)"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.27
    for i, metric in enumerate(["hit@1", "hit@3", "MRR@10"]):
        vals = [results[m][metric] * 100 for m in labels]
        bars = ax.bar([x + (i - 1) * width for x in range(3)], vals, width, label=metric,
                      color=["#9fb4ea", "#3b6fd8", "#1d3f91"][i])
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)
    ax.set_xticks(range(3), list(labels.values()))
    ax.set(ylim=(0, 105), ylabel="%", title=f"Retrieval quality on {len(questions)} hand-written questions")
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "retrieval_eval.png", dpi=140)


if __name__ == "__main__":
    main()
