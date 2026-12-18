# langgraph-rag-eval-starter

[简体中文](./README.md) | **English** | [Live Demo (API Docs)](https://agent.justvibe.cloud/)

A production-oriented **Python + FastAPI + LangGraph** stateful AI agent and hybrid RAG evaluation starter. It ships with a **zero-API-key deterministic local mode** so you can run the full state machine, Human-in-the-Loop approval flow, SSE streaming API, and 20-case offline evaluation suite immediately — or flip `LLM_MODE=openai` in `.env` to connect any OpenAI-compatible provider (OpenAI, DeepSeek, Qwen, or vLLM).

---

## State Machine Architecture

```mermaid
flowchart TD
  Start([START]) --> Router["router<br/>Intent & Risk Routing"]
  Router -->|direct| Direct["direct_reply"] --> End([END])
  Router -->|high_risk| HITL["high_risk_approval<br/>LangGraph interrupt() pause<br/>Wait for Command(resume=...)"] --> End
  Router -->|rag| Retrieve["retrieve<br/>BM25 + Vector RRF"]
  Retrieve --> Grade["grade_docs<br/>Self-RAG Relevance Grader"]
  Grade -->|relevant / cap reached| Generate["generate<br/>Grounded Answer with [doc_id]"] --> End
  Grade -->|low score & rewrite < 2| Rewrite["rewrite_query<br/>Query Rewriting"] --> Retrieve
```

---

## Key Features

- **Native LangGraph HITL Approval**: High-risk operations (refunds, destructive deletes, production actions) pause execution via `langgraph.types.interrupt()` and persist graph state with `MemorySaver` keyed by `thread_id`. Operators approve or reject via `POST /api/chat/resume` using `Command(resume=...)`.
- **Self-RAG Grader with Loop Guard**: Automatically rewrites queries when initial retrieval relevance falls below threshold, strictly capped at `max_rewrites=2` with honest fallback to prevent infinite loops.
- **Three-Mode Hybrid Retriever**: Implements mixed Chinese/English tokenization with BM25, lightweight n-gram TF-IDF cosine vector retrieval, and Reciprocal Rank Fusion (`RRF, k=60`) to balance exact error codes and semantic recall.
- **FastAPI SSE Endpoint**: `POST /api/chat/stream` emits an `event: meta` payload (route, execution trace, citations) followed by OpenAI-compatible delta SSE chunks and `data: [DONE]`.
- **20-Case Offline Eval Harness (`eval/run_eval.py`)**: Benchmarks `vector`, `bm25`, and `hybrid` on `Recall@3`, `MRR@3`, keyword coverage, and citation `Groundedness`, writing a full report to [eval/report.md](./eval/report.md).

---

## Offline Benchmark Results (20-Case Suite)

| Strategy | Recall@3 | MRR@3 | Keyword Hit Rate | Citation Groundedness |
| :--- | :---: | :---: | :---: | :---: |
| `vector` | 100.0% | 1.000 | 100.0% | 100.0% |
| `bm25` | 100.0% | 1.000 | 100.0% | 100.0% |
| `hybrid` (RRF, `k=60`) | 100.0% | 1.000 | 100.0% | 100.0% |

> Note: These numbers reflect the baseline 16-document engineering corpus. Swap `data/corpus.json` and `data/eval_dataset.json` with larger domain corpora and re-run `.venv/bin/python eval/run_eval.py` to quantify hybrid gains. Full per-case output is in [eval/report.md](./eval/report.md).

---

## Quick Start

```bash
# 1. Create virtualenv and install dependencies (uv recommended)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Run all unit & integration tests
.venv/bin/pytest -v

# 3. Run the 20-case offline evaluation and refresh eval/report.md
.venv/bin/python eval/run_eval.py

# 4. Start the FastAPI server (zero-key mock mode by default)
.venv/bin/uvicorn agent_kit.api.app:app --reload --port 8000
```

### API Examples (HITL Interrupt & Resume + SSE)

```bash
# 1) Trigger a high-risk action -> pauses at LangGraph interrupt()
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Please execute refund for order ORD-2026-01","thread_id":"demo-1"}'

# 2) Resume with operator approval
curl -X POST http://127.0.0.1:8000/api/chat/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"demo-1","approved":true,"reviewer":"alice","note":"Ticket verified"}'

# 3) Stream RAG answer over SSE
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"Why does RRF improve hybrid retrieval?"}'
```

---

## License

MIT
