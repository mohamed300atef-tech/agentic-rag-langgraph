"""CLI and REST API.

CLI:  PYTHONPATH=src python -m agentic_rag.app "How do I run a task after sending the response?"
API:  uvicorn agentic_rag.app:api --app-dir src   →  POST /ask {"question": "..."}
"""
from __future__ import annotations

import sys
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from agentic_rag.corpus import load_chunks
from agentic_rag.graph import build_graph, default_llm
from agentic_rag.retriever import HybridRetriever


@lru_cache
def graph():
    return build_graph(default_llm(), HybridRetriever(load_chunks()))


def ask(question: str) -> dict:
    out = graph().invoke({"question": question})
    return {k: out.get(k) for k in ("answer", "citations", "grounded", "trace")}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


api = FastAPI(title="Agentic RAG over the FastAPI docs", version="1.0.0")


@api.post("/ask")
def ask_endpoint(q: Question) -> dict:
    return ask(q.question)


if __name__ == "__main__":
    result = ask(" ".join(sys.argv[1:]) or "How do I run code after returning a response?")
    print(result["answer"], "\n")
    for c in result["citations"]:
        print(f"[{c['n']}] {c['title']}  {c['url']}")
    print("\ntrace:", *result["trace"], sep="\n  ")
