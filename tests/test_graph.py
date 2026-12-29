"""Graph behaviour with a scripted fake LLM: no API key or network needed."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_rag.corpus import load_chunks
from agentic_rag.graph import MAX_REWRITES, NOT_FOUND, TOP_K, build_graph
from agentic_rag.retriever import HybridRetriever

RETRIEVER = HybridRetriever(load_chunks())


def run(responses: list[str], question: str = "How do I run work after sending the response?"):
    return build_graph(FakeListChatModel(responses=responses), RETRIEVER).invoke({"question": question})


def test_happy_path_answers_with_citations():
    grades = ["yes"] + ["no"] * (TOP_K - 1)
    out = run(grades + ["Use BackgroundTasks and call .add_task() [1].", "yes"])
    assert out["citations"] and out["citations"][0]["url"].startswith("https://fastapi.tiangolo.com/tutorial/")
    assert out["grounded"] is True
    assert [t.split(":")[0] for t in out["trace"]] == ["retrieve", "grade", "generate", "grounded"]


def test_rewrites_query_when_nothing_is_relevant():
    out = run(["no"] * TOP_K + ["BackgroundTasks add_task"] + ["yes"] * TOP_K + ["Use BackgroundTasks [2].", "yes"])
    assert any(t.startswith("rewrite") for t in out["trace"])
    assert out["query"] == "BackgroundTasks add_task"
    assert out["answer"].startswith("Use BackgroundTasks")


def test_refuses_honestly_after_max_rewrites():
    responses = []
    for i in range(MAX_REWRITES + 1):
        responses += ["no"] * TOP_K + ([f"query {i}"] if i < MAX_REWRITES else [])
    out = run(responses, "What is the capital of France?")
    assert out["answer"] == NOT_FOUND
    assert out["citations"] == []


def test_ungrounded_answer_is_flagged():
    out = run(["yes"] * TOP_K + ["FastAPI was released in 1999 [1].", "no"])
    assert out["grounded"] is False


def test_hybrid_retriever_finds_the_right_page():
    assert "cors" in [c.page for c in RETRIEVER.search("allow requests from another origin (CORS)", k=3)]
