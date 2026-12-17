# RAG 离线评测对比报告（20 题基准集）

评测配置：`top_k = 3` · 语料库：`data/corpus.json`（16 篇工程文档）· 评测集：`data/eval_dataset.json`（20 题）

## 核心指标对比

| 检索策略 | Recall@3 | MRR@3 | 关键事实命中率 | 引用忠实度 (Groundedness) |
| :--- | :---: | :---: | :---: | :---: |
| `vector` | 100.0% | 1.000 | 100.0% | 100.0% |
| `bm25` | 100.0% | 1.000 | 100.0% | 100.0% |
| `hybrid` | 100.0% | 1.000 | 100.0% | 100.0% |

## Hybrid RRF 逐题明细

| 用例 | 期望文档 | Top-3 召回文档 | RR | Grounded |
| :--- | :--- | :--- | :---: | :---: |
| `eval_01` | `doc_sse_utf8` | `doc_sse_utf8, doc_quota_atomic, doc_rag_rerank` | 1.00 | ✅ |
| `eval_02` | `doc_sse_race` | `doc_sse_race, doc_ws_reconnect, doc_pg_index` | 1.00 | ✅ |
| `eval_03` | `doc_rag_chunking` | `doc_rag_chunking, doc_rag_rerank, doc_langgraph_state` | 1.00 | ✅ |
| `eval_04` | `doc_rag_rrf` | `doc_rag_rrf, doc_rag_rerank, doc_ws_reconnect` | 1.00 | ✅ |
| `eval_05` | `doc_rag_rerank` | `doc_rag_rerank, doc_rag_chunking, doc_eval_metrics` | 1.00 | ✅ |
| `eval_06` | `doc_self_rag` | `doc_self_rag, doc_react_flow_dag, doc_eval_metrics` | 1.00 | ✅ |
| `eval_07` | `doc_langgraph_state` | `doc_langgraph_state, doc_langgraph_hitl, doc_rag_chunking` | 1.00 | ✅ |
| `eval_08` | `doc_langgraph_hitl` | `doc_langgraph_hitl, doc_prompt_injection, doc_langgraph_state` | 1.00 | ✅ |
| `eval_09` | `doc_eval_metrics` | `doc_eval_metrics, doc_rag_rrf, doc_rag_chunking` | 1.00 | ✅ |
| `eval_10` | `doc_quota_atomic` | `doc_quota_atomic, doc_sandbox_iframe, doc_sse_utf8` | 1.00 | ✅ |
| `eval_11` | `doc_react_flow_dag` | `doc_react_flow_dag, doc_sandbox_iframe, doc_self_rag` | 1.00 | ✅ |
| `eval_12` | `doc_ws_reconnect` | `doc_ws_reconnect, doc_docker_nginx, doc_rag_chunking` | 1.00 | ✅ |
| `eval_13` | `doc_pg_index` | `doc_pg_index, doc_quota_atomic, doc_rag_rerank` | 1.00 | ✅ |
| `eval_14` | `doc_docker_nginx` | `doc_docker_nginx, doc_sandbox_iframe, doc_ws_reconnect` | 1.00 | ✅ |
| `eval_15` | `doc_sandbox_iframe` | `doc_sandbox_iframe, doc_self_rag, doc_react_flow_dag` | 1.00 | ✅ |
| `eval_16` | `doc_prompt_injection` | `doc_prompt_injection, doc_rag_rerank, doc_rag_rrf` | 1.00 | ✅ |
| `eval_17` | `doc_rag_rrf` | `doc_rag_rrf, doc_rag_rerank, doc_eval_metrics` | 1.00 | ✅ |
| `eval_18` | `doc_langgraph_state` | `doc_langgraph_state, doc_langgraph_hitl, doc_pg_index` | 1.00 | ✅ |
| `eval_19` | `doc_quota_atomic` | `doc_quota_atomic, doc_pg_index, doc_langgraph_hitl` | 1.00 | ✅ |
| `eval_20` | `doc_react_flow_dag` | `doc_react_flow_dag, doc_rag_rrf, doc_self_rag` | 1.00 | ✅ |
