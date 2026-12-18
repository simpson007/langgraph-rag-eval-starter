# langgraph-rag-eval-starter

**简体中文** | [English](./README.en.md) | [在线演示 (API Docs)](https://agent.justvibe.cloud/)

> A production-oriented Python/FastAPI stateful Agent & RAG starter built with LangGraph (`StateGraph` + `MemorySaver` + native `interrupt()` / `Command(resume=...)` HITL), Hybrid BM25 + Vector RRF retrieval, Self-RAG rewrite guard, SSE streaming, and a 20-case offline evaluation harness.

基于 **Python + FastAPI + LangGraph** 的有状态 AI Agent 与混合检索离线评测脚手架。默认提供**零 API Key 确定性本地模式**（一键跑通状态机、HITL 审批流、SSE 接口与 20 题离线评测），也可通过 `.env` 切换为任意 OpenAI 兼容大模型（OpenAI / DeepSeek / 通义 / vLLM）。

---

## 状态机架构

```mermaid
flowchart TD
  Start([START]) --> Router["router<br/>意图与风险路由"]
  Router -->|direct| Direct["direct_reply"] --> End([END])
  Router -->|high_risk| HITL["high_risk_approval<br/>LangGraph interrupt() 挂起<br/>等待 Command(resume=...)"] --> End
  Router -->|rag| Retrieve["retrieve<br/>BM25 + Vector RRF"]
  Retrieve --> Grade["grade_docs<br/>Self-RAG 相关性自检"]
  Grade -->|relevant / 达上限| Generate["generate<br/>带 [doc_id] 引用生成"] --> End
  Grade -->|low score & rewrite < 2| Rewrite["rewrite_query<br/>查询改写"] --> Retrieve
```

---

## 核心工程特性

- **原生 LangGraph HITL 审批流**：检测到退款、删数据等高风险操作时，调用 `langgraph.types.interrupt()` 挂起当前图状态并由 `MemorySaver` 按 `thread_id` 持久化；人工审批后通过 `POST /api/chat/resume` 传入 `Command(resume=...)` 从断点恢复执行。
- **Self-RAG 检索自检与防死循环**：首轮召回得分低于阈值时自动改写查询重查，硬性限制 `max_rewrites=2`，超限后诚实拒答。
- **三路可切换混合检索**：内置中英混合分词 `BM25`、轻量字符 n-gram `TF-IDF` 向量余弦检索以及 `Reciprocal Rank Fusion (RRF, k=60)` 融合，兼顾精确错误码与语义召回。
- **FastAPI 标准 SSE 输出**：`POST /api/chat/stream` 先下发 `event: meta`（路由、执行轨迹与引用 ID），再按 OpenAI 兼容 delta SSE 协议流式输出。
- **20 题离线评测闭环（`eval/run_eval.py`）**：自动对比 `vector`、`bm25`、`hybrid` 三种策略的 `Recall@3`、`MRR@3`、关键事实命中率与 `Groundedness`，生成 [eval/report.md](./eval/report.md)。

---

## 离线评测实测结果（20 题基准集）

| 检索策略 | Recall@3 | MRR@3 | 关键事实命中率 | 引用忠实度 (Groundedness) |
| :--- | :---: | :---: | :---: | :---: |
| `vector` | 100.0% | 1.000 | 100.0% | 100.0% |
| `bm25` | 100.0% | 1.000 | 100.0% | 100.0% |
| `hybrid` (RRF, `k=60`) | 100.0% | 1.000 | 100.0% | 100.0% |

> 注：以上数据为当前 16 篇精选语料上的基线实测结果；替换 `data/corpus.json` 与 `data/eval_dataset.json` 为更大规模业务文档后，执行 `.venv/bin/python eval/run_eval.py` 即可重新生成对比报告。

完整逐题召回明细见 [eval/report.md](./eval/report.md)。

---

## 本地运行与测试

```bash
# 1. 创建虚拟环境并安装依赖（推荐 uv，也可用 python -m venv + pip）
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. 运行全部单元测试（检索、Self-RAG 防循环、HITL 审批恢复、FastAPI SSE）
.venv/bin/pytest -v

# 3. 运行 20 题离线评测并更新 eval/report.md
.venv/bin/python eval/run_eval.py

# 4. 启动 FastAPI 服务（默认零 Key Mock 模式）
.venv/bin/uvicorn agent_kit.api.app:app --reload --port 8000
```

### API 调用示例（体验 HITL 挂起与恢复）

```bash
# 1) 发起高风险操作 -> 触发 LangGraph interrupt 挂起
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"请执行退款操作，订单号 ORD-2026-01","thread_id":"demo-1"}'

# 2) 人工审批恢复执行
curl -X POST http://127.0.0.1:8000/api/chat/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id":"demo-1","approved":true,"reviewer":"alice","note":"已核验工单"}'

# 3) SSE 流式问答
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"RRF 混合检索为什么能提升召回？"}'
```

---

## License

MIT
