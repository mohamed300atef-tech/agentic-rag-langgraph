# Agentic RAG with LangGraph

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-core%201.7-2E7D32)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

A question-answering assistant over the **FastAPI documentation** that behaves like an agent, not a one-shot RAG pipeline. It **grades its own search results**, **rewrites the query** when they are off-topic, answers **only from retrieved passages with citations**, **checks its answer for grounding**, and **says "not found" instead of guessing**.

![Agent graph](reports/agent_graph.png)

## Why agentic?
A plain RAG pipeline retrieves once and answers from whatever came back, even when the passages are irrelevant, which is where hallucinations come from. This graph adds three checks:

| Step | What it prevents |
|---|---|
| **Grade** each retrieved passage (LLM yes/no) | Answering from off-topic context |
| **Rewrite** the query, up to 2 times | Missing the answer because the user's wording differs from the docs |
| **Grounding check** on the final answer | Claims that aren't supported by the sources |

If nothing relevant is found after the retries, it answers *"I couldn't find this in the FastAPI tutorial, so I won't guess."*

## Retrieval quality (measured)
Hybrid search fuses **BM25** (exact keywords such as `BackgroundTasks`) with **TF-IDF** (softer matching) using **Reciprocal Rank Fusion**. On 32 hand-written questions phrased like real users ask them (not copied from headings), over 374 doc sections from 40 tutorial pages:

| Retriever | Hit@1 | Hit@3 | MRR@10 |
|---|---|---|---|
| BM25 | 78.1% | 93.8% | 0.862 |
| TF-IDF | 78.1% | 93.8% | 0.872 |
| **Hybrid (RRF)** | **81.2%** | **93.8%** | **0.889** |

![Retrieval evaluation](reports/retrieval_eval.png)

Reproduce with `PYTHONPATH=src python -m agentic_rag.evaluate`, which writes [`reports/retrieval_eval.json`](reports/retrieval_eval.json). The retriever runs locally with no embedding API, so it's fast and free.

## Why the rewrite step matters (real retriever output)
A user asks: *"My React app on another domain gets blocked when it calls my API"*. None of those words appear in the CORS page, so the first search misses it:

| Query | Top passages retrieved |
|---|---|
| the user's words | Security › First Steps · Classes as Dependencies · Testing · First Steps |
| rewritten: `CORS middleware allow origins` | **CORS › Use `CORSMiddleware`** · CORS › More info · Middleware · CORS › Wildcards |

A plain RAG pipeline would answer from the first, irrelevant list. Here the grader rejects those passages, the agent rewrites the query, and the answer is built from the CORS page with a citation such as
`[1] CORS (Cross-Origin Resource Sharing) › Use CORSMiddleware: https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware`.

Every response from the CLI/API includes a **trace** of the path the agent took (`retrieve → grade → rewrite → retrieve → grade → generate → grounded`). The answer wording depends on the LLM you connect.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env        # pick a provider: OpenAI, xAI Grok, or a local Ollama model (free)
export $(cat .env | xargs)

PYTHONPATH=src python -m agentic_rag.app "How do I run code after returning a response?"
uvicorn agentic_rag.app:api --app-dir src      # POST /ask {"question": "..."}  → http://127.0.0.1:8000/docs
pytest                                         # graph tests use a scripted fake LLM: no key, no network
```

## Tests
The graph's control flow is tested with LangChain's `FakeListChatModel`, so each branch is checked deterministically:
- relevant docs → answer with valid citation URLs → grounded,
- nothing relevant → query rewritten → second retrieval → answer,
- still nothing after 2 rewrites → honest "not found",
- an answer that isn't supported by the context is flagged `grounded: false`.

## Project structure
```
src/agentic_rag/corpus.py      download docs, split by section, keep a citable URL per chunk
src/agentic_rag/retriever.py   BM25 + TF-IDF + Reciprocal Rank Fusion
src/agentic_rag/graph.py       LangGraph state machine (retrieve, grade, rewrite, generate, grounding)
src/agentic_rag/evaluate.py    retrieval metrics on data/eval_questions.jsonl
src/agentic_rag/app.py         CLI + FastAPI /ask endpoint
```

## Next steps
- Add dense embeddings as a third retriever in the fusion.
- Measure answer faithfulness on the question set with an LLM judge (e.g. RAGAS).
- Stream the trace to a small chat UI.

## Data
[FastAPI tutorial docs](https://github.com/fastapi/fastapi/tree/master/docs/en/docs/tutorial) (MIT license), downloaded on first run.

## Author
**Mohamed Atef Elsayed**, AI Engineer · ML Engineer · Data Scientist
[LinkedIn](https://www.linkedin.com/in/mohamed-atef-elsayed) · [Portfolio](https://mohamedatefelsayed.vercel.app)
