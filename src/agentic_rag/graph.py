"""Agentic (corrective) RAG as a LangGraph state machine.

    retrieve → grade ─┬─ relevant docs ─────────────→ generate → check grounding → END
                      ├─ none relevant, retries left → rewrite query → retrieve
                      └─ none relevant, no retries ──→ honest "not found" → END

Every LLM call goes through LangChain's chat-model interface, so any OpenAI-compatible
provider works (OpenAI, xAI Grok, Groq, a local Ollama model, ...).
"""
from __future__ import annotations

import os
import re
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agentic_rag.corpus import Chunk
from agentic_rag.retriever import HybridRetriever

MAX_REWRITES = 2
TOP_K = 4
NOT_FOUND = "I couldn't find this in the FastAPI tutorial, so I won't guess."


class State(TypedDict, total=False):
    question: str
    query: str
    docs: list[Chunk]
    relevant: list[Chunk]
    rewrites: int
    answer: str
    citations: list[dict]
    grounded: bool
    trace: list[str]


GRADE_PROMPT = (
    "You check search results for a question about the FastAPI web framework.\n"
    "Question: {question}\n\nDocument:\n{doc}\n\n"
    "Does this document contain information that helps answer the question? Reply with only yes or no."
)
REWRITE_PROMPT = (
    "The search for this question found nothing relevant in the FastAPI tutorial:\n{question}\n"
    "Previous search query: {query}\n"
    "Write one better search query using the technical terms FastAPI's docs would use. Reply with the query only."
)
ANSWER_SYSTEM = (
    "You answer questions about FastAPI using ONLY the numbered context passages. "
    "Cite passages inline like [1] or [2]. If the context is not enough, say so. Be concise and practical."
)
GROUNDED_PROMPT = (
    "Context:\n{context}\n\nAnswer:\n{answer}\n\n"
    "Is every claim in the answer supported by the context? Reply with only yes or no."
)


def _yes(text: str) -> bool:
    return text.strip().lower().startswith("yes")


def _context(docs: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {d.text[:1800]}" for i, d in enumerate(docs, 1))


def build_graph(llm: BaseChatModel, retriever: HybridRetriever):
    def ask(prompt: str) -> str:
        return str(llm.invoke([HumanMessage(prompt)]).content)

    def retrieve(state: State) -> State:
        query = state.get("query") or state["question"]
        docs = retriever.search(query, k=TOP_K)
        return {"query": query, "docs": docs, "trace": [*state.get("trace", []), f"retrieve: {query!r} → {len(docs)} passages"]}

    def grade(state: State) -> State:
        relevant = [d for d in state["docs"] if _yes(ask(GRADE_PROMPT.format(question=state["question"], doc=d.text[:1500])))]
        return {"relevant": relevant, "trace": [*state["trace"], f"grade: {len(relevant)}/{len(state['docs'])} relevant"]}

    def route(state: State) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state.get("rewrites", 0) < MAX_REWRITES else "not_found"

    def rewrite(state: State) -> State:
        query = ask(REWRITE_PROMPT.format(question=state["question"], query=state["query"])).strip().strip('"')
        return {"query": query, "rewrites": state.get("rewrites", 0) + 1, "trace": [*state["trace"], f"rewrite → {query!r}"]}

    def generate(state: State) -> State:
        docs = state["relevant"]
        msg = llm.invoke([SystemMessage(ANSWER_SYSTEM), HumanMessage(f"Context:\n{_context(docs)}\n\nQuestion: {state['question']}")])
        answer = str(msg.content).strip()
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(docs)})
        citations = [{"n": n, "title": docs[n - 1].title, "url": docs[n - 1].url} for n in used]
        return {"answer": answer, "citations": citations, "trace": [*state["trace"], f"generate: {len(citations)} citation(s)"]}

    def check_grounding(state: State) -> State:
        ok = _yes(ask(GROUNDED_PROMPT.format(context=_context(state["relevant"]), answer=state["answer"])))
        return {"grounded": ok, "trace": [*state["trace"], f"grounded: {ok}"]}

    def not_found(state: State) -> State:
        return {"answer": NOT_FOUND, "citations": [], "grounded": True, "trace": [*state["trace"], "not found → honest refusal"]}

    g = StateGraph(State)
    for name, fn in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("generate", generate),
                     ("check_grounding", check_grounding), ("not_found", not_found)]:
        g.add_node(name, fn)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route, {"generate": "generate", "rewrite": "rewrite", "not_found": "not_found"})
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check_grounding")
    g.add_edge("check_grounding", END)
    g.add_edge("not_found", END)
    return g.compile()


def default_llm() -> BaseChatModel:
    """Any OpenAI-compatible endpoint, configured with environment variables."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        base_url=os.environ.get("LLM_BASE_URL") or None,
        api_key=os.environ.get("LLM_API_KEY", "not-needed-for-ollama"),
        temperature=0,
    )
