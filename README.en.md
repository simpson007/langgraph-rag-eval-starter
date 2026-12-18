# Agent Workbench · LangGraph + RAG + Eval

[简体中文](./README.md) · [Architecture & interview notes](./docs/design.md) · [Generated evaluation report](./eval/report.md)

An inspectable full-stack AI engineering workbench, joining streaming, retrieval, durable graph state, human-in-the-loop simulation and reproducible evaluation.

![Agent Lab](./docs/screenshots/agent-lab.png)

## Highlights

- **Live model streaming:** BYOK for OpenAI, DeepSeek and DashScope, or a server-configured OpenAI-compatible gateway. Upstream SSE deltas pass through LangGraph custom events to FastAPI and the browser. Default zero-key mock mode is explicitly deterministic, not model inference.
- **Knowledge management:** Markdown, TXT and text-layer PDFs; boundary-aware chunks with source/page/offsets, content deduplication and workspace isolation. Compare BM25, character-bigram TF-IDF cosine, and RRF scores/ranks side by side.
- **Stateful conversations:** native SQLite checkpointer, bounded completed message history, follow-up retrieval expansion and native `interrupt` / `Command(resume=...)`. Pending approval persists across reloads and restarts; the approval action is simulated and has no external side effects.
- **Evaluation:** 20 baseline cases, 4 multi-document challenge cases and 30 route probes. Real measured Recall@K, MRR, Hit@K, keyword coverage, citation checks and per-case details. CLI and web use the same implementation, with JSON export.

## Run

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/python eval/run_eval.py
.venv/bin/uvicorn agent_kit.api.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ or the [API docs](http://127.0.0.1:8000/docs). Select **BYOK** in the workbench to enter your own model credentials, or configure `.env` using `.env.example`. No real provider requests are made in mock mode.

## Design & limitations

- Agent: `router → retrieve → grade_docs → rewrite_query (bounded) / generate → finalize`, with direct and simulated HITL branches. Relevance grading uses a heuristic candidate cosine threshold, not RRF itself. Insufficient evidence is surfaced instead of inventing references.
- RRF combines candidate ranks, not raw score scales. Character TF-IDF is a sparse lexical vector baseline, **not dense neural embeddings**.
- A random HttpOnly workspace cookie scopes document and thread access; one process with SQLite and in-process per-thread locks. This is a portfolio/demo, not a production multi-tenant auth system.
- BYOK keys are not persisted, fixed HTTPS destinations are allowlisted, and model errors are sanitized. Uploaded content/query may be sent to the configured model; do not upload sensitive material. Runtime persistence is ignored by Git.
- PDF extraction is text-layer only and bounded; production deployment needs authentication, rate limits, document parsing isolation, retention, shared locking and durable multi-worker infrastructure.
- Baseline cases are small, deliberately transparent regression examples. Multi-document challenge failures and ambiguous rule-based routing probes are retained. Citation matching and mock keyword coverage are **not semantic faithfulness**. A real provider test requires a supplied key.

See the [Chinese README](./README.md) for the API table and demo sequence, and [eval/report.md](./eval/report.md) for measured results. The online demo has not been redeployed with this local upgrade.

![Knowledge comparison](./docs/screenshots/knowledge.png)

![Evaluation](./docs/screenshots/evaluation.png)

MIT
