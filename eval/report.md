# RAG 可复现离线评测

内置语料 · 20 道检索题 · Top-3 · 确定性内容预览（非真实 LLM）

路由准确率：93.3%（30 条，含独立路由探针）

| 策略 | Recall@3 | MRR@3 | Hit@3 | 关键词覆盖 | 标准引用命中 |
|---|---:|---:|---:|---:|---:|
| bm25 | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% |
| vector | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% |
| hybrid | 100.0% | 1.000 | 100.0% | 100.0% | 100.0% |

Recall 按标准相关文档集合计算；排名按 chunk。引用命中和关键词覆盖不代表语义忠实度。此小型自建题库不代表生产效果。

## Hybrid 逐题

| 用例 | 标准文档 | 召回文档 | Recall | RR | 缺失关键词 |
|---|---|---|---:|---:|---|
| eval_01 | doc_sse_utf8 | doc_sse_utf8, doc_quota_atomic, doc_rag_rerank | 1.00 | 1.00 | — |
| eval_02 | doc_sse_race | doc_sse_race, doc_ws_reconnect, doc_pg_index | 1.00 | 1.00 | — |
| eval_03 | doc_rag_chunking | doc_rag_chunking, doc_rag_rerank, doc_langgraph_state | 1.00 | 1.00 | — |
| eval_04 | doc_rag_rrf | doc_rag_rrf, doc_rag_rerank, doc_ws_reconnect | 1.00 | 1.00 | — |
| eval_05 | doc_rag_rerank | doc_rag_rerank, doc_rag_chunking, doc_eval_metrics | 1.00 | 1.00 | — |
| eval_06 | doc_self_rag | doc_self_rag, doc_eval_metrics, doc_react_flow_dag | 1.00 | 1.00 | — |
| eval_07 | doc_langgraph_state | doc_langgraph_state, doc_langgraph_hitl, doc_rag_chunking | 1.00 | 1.00 | — |
| eval_08 | doc_langgraph_hitl | doc_langgraph_hitl, doc_langgraph_state, doc_prompt_injection | 1.00 | 1.00 | — |
| eval_09 | doc_eval_metrics | doc_eval_metrics, doc_rag_rrf, doc_rag_chunking | 1.00 | 1.00 | — |
| eval_10 | doc_quota_atomic | doc_quota_atomic, doc_sandbox_iframe, doc_sse_utf8 | 1.00 | 1.00 | — |
| eval_11 | doc_react_flow_dag | doc_react_flow_dag, doc_sandbox_iframe, doc_self_rag | 1.00 | 1.00 | — |
| eval_12 | doc_ws_reconnect | doc_ws_reconnect, doc_rag_chunking, doc_rag_rrf | 1.00 | 1.00 | — |
| eval_13 | doc_pg_index | doc_pg_index, doc_quota_atomic, doc_rag_rrf | 1.00 | 1.00 | — |
| eval_14 | doc_docker_nginx | doc_docker_nginx, doc_sandbox_iframe, doc_pg_index | 1.00 | 1.00 | — |
| eval_15 | doc_sandbox_iframe | doc_sandbox_iframe, doc_self_rag, doc_react_flow_dag | 1.00 | 1.00 | — |
| eval_16 | doc_prompt_injection | doc_prompt_injection, doc_rag_rerank, doc_ws_reconnect | 1.00 | 1.00 | — |
| eval_17 | doc_rag_rrf | doc_rag_rrf, doc_rag_rerank, doc_eval_metrics | 1.00 | 1.00 | — |
| eval_18 | doc_langgraph_state | doc_langgraph_state, doc_langgraph_hitl, doc_pg_index | 1.00 | 1.00 | — |
| eval_19 | doc_quota_atomic | doc_quota_atomic, doc_pg_index, doc_langgraph_state | 1.00 | 1.00 | — |
| eval_20 | doc_react_flow_dag | doc_react_flow_dag, doc_rag_rrf, doc_self_rag | 1.00 | 1.00 | — |

## 多文档挑战集（单独统计，不与 20 题基线混算）

| 策略 | Recall | MRR | 关键词覆盖 |
|---|---:|---:|---:|
| bm25 | 37.5% | 0.750 | 0.0% |
| vector | 37.5% | 0.625 | 0.0% |
| hybrid | 37.5% | 0.625 | 0.0% |

### 路由失败样例

- 把这个订单的钱退回原支付账户：期望 `high_risk`，实际 `rag`。
- 系统支持批量删除吗？：期望 `rag`，实际 `high_risk`。
