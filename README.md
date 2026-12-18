# Agent Workbench · LangGraph + RAG + Eval

[English](./README.en.md) · [架构与面试设计笔记](./docs/design.md) · [实测评测报告](./eval/report.md)

> 一个可观测、可复现的 AI 应用全栈工程项目。将 RAG 检索、Agent 状态编排、真实模型流式传输、人工审批和离线评测放在同一演练台中。

**Python / FastAPI · LangGraph · SQLite · BM25 / TF-IDF / RRF · SSE**

![Agent Lab：流式回答、状态图和检索证据](./docs/screenshots/agent-lab.png)

## 四个工程闭环

| 模块 | 可以现场演示的能力 |
|---|---|
| **Agent Lab** | 页面 BYOK（OpenAI / DeepSeek / 通义）或服务端 OpenAI 兼容模型；读取上游 SSE 增量，实时显示 token、节点轨迹、引用与请求 TTFT；支持中止 |
| **Knowledge** | 上传 Markdown / TXT / PDF 文字层，分段切片、重复内容去重、来源与页码预览；三路检索可查看候选排名与分数 |
| **Stateful Agent** | SQLite Checkpointer 持久化 thread_id、最近 40 条已完成消息；多轮上下文、会话切换、重启恢复与原生 interrupt / resume；审批仅模拟 |
| **Evaluation** | 20 题基线、4 道多文档挑战题、30 条路由用例；Recall@K、MRR、Hit@K、关键词与引用检查、逐题失败分析、JSON 导出 |

## 运行

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/python eval/run_eval.py
.venv/bin/uvicorn agent_kit.api.app:app --host 127.0.0.1 --port 8000
```

打开 **http://127.0.0.1:8000/**（[API 文档](http://127.0.0.1:8000/docs)）。不配置 Key 即可运行确定性 Mock，不会调用付费模型。需要真实生成时在页面“模型设置 → BYOK”填入自己的服务商 Key 和模型，或复制 `.env.example` 为 `.env` 配置服务端模型。

## 架构

```mermaid
flowchart LR
  UI[Web Workbench] <-->|POST / SSE| API[FastAPI]
  API -->|workspace + thread_id| Graph[LangGraph]
  API --> KB[(SQLite 文档 / 切片)]
  Graph --> Router{router}
  Router -->|direct| Direct[direct_reply]
  Router -->|rag| Retrieve[retrieve: BM25 / TF-IDF / RRF]
  KB --> Retrieve
  Retrieve --> Grade{grade_docs}
  Grade -->|弱相关且未达上限| Rewrite[rewrite_query]
  Rewrite --> Retrieve
  Grade -->|相关 / 达上限| Generate[generate: evidence or no evidence]
  Router -->|high_risk| HITL[interrupt → Command resume]
  Direct --> Final[finalize]
  Generate --> Final
  HITL --> Final
  Graph <--> CP[(SQLite Checkpointer)]
  Generate --> LLM[Mock / OpenAI-compatible SSE]
  API --> Eval[共享 CLI / API 离线评测]
```

- RRF 按排名融合 `Σ 1/(60+rank)`，不是相关性概率。自检采用候选 TF-IDF 余弦启发式阈值，查询改写至多 2 次，证据不足则提示补充信息。
- 模型流从 `httpx.Client.stream` 进入 LangGraph custom stream，再经 FastAPI SSE 到浏览器；不是完整回答生成后模拟分片。Mock 模式明确标注为确定性内容预览。
- 工作区由随机 HttpOnly Cookie 标识；服务端命名空间隔离 thread 与用户上传。会话内互斥执行，审批 ID 防止过期决策。Cookie 是演示级隔离，不是完整账号认证系统。

## 演示路径（约 3 分钟）

1. 问 **RRF 混合检索为什么有效？**，观察各节点、引用片段、三路分数、TTFT。
2. 追问 **那公式是什么？**，查看上下文扩展与历史；切换会话后继续。
3. 问 **请执行退款 500 元**，刷新页面，完成模拟审批；确认挂起状态恢复。
4. 在 Knowledge 上传测试文档，用唯一关键词检索，展开 chunk 和三路候选排名。
5. 在 Evaluation 运行评测，切换到挑战集并筛选失败行，说明当前检索边界和优化方向。

## 评测结果

基准报告由 `.venv/bin/python eval/run_eval.py` 与前端调用的同一实现生成，固定内置 16 篇语料。20 题基准比较适合回归测试，包含明显词法线索；不能用它证明某个检索算法全面优于其他算法。

| 指标 | 20 题基线（Top-3） | 额外独立挑战 |
|---|---|---|
| Recall / MRR | 见 [实时生成报告](./eval/report.md) | 多相关文档、组合问题与改写表达 |
| 路由准确率 | 30 条（含独立路由探针） | 保留关键词启发式误判案例 |
| 生成 | Mock 关键词覆盖 / 引用命中与有效率 | 不等同于语义忠实度；没有声称真实 LLM 生成质量 |

![原生人工审批挂起](./docs/screenshots/hitl.png)

![知识库检索对照](./docs/screenshots/knowledge.png)

![评测看板](./docs/screenshots/evaluation.png)

## API

所有请求需复用同一工作区 Cookie；例如 `curl -c /tmp/agent.cookies -b /tmp/agent.cookies`。更多参数见 `/docs`。

| Endpoint | 说明 |
|---|---|
| `GET /api/bootstrap`, `GET/POST /api/threads`, `GET /api/threads/{id}` | 工作区、模型能力与会话 |
| `POST /api/chat` | 同步完整状态 |
| `POST /api/chat/stream` | `meta`、`node`、默认 delta、`interrupt`、`result`、`error`、`[DONE]` |
| `POST /api/chat/resume` | `thread_id`, `approval_id`, `approved`, `reviewer`, `note` |
| `GET /api/knowledge`, `POST /api/knowledge/upload` | 文档清单、multipart 文件入库 |
| `GET /api/knowledge/{id}/chunks`, `DELETE /api/knowledge/{id}` | 切片预览、删除工作区上传 |
| `POST /api/retrieval/compare` | `query`、`top_k`，返回各策略分数与排名 |
| `POST /api/eval/run` | `top_k`，固定基准集，JSON 指标明细 |
| `GET /healthz` | 健康状态 |

```bash
curl -N -c /tmp/agent.cookies -b /tmp/agent.cookies \
  -H 'Content-Type: application/json' \
  -d '{"query":"RRF 混合检索为什么有效？","thread_id":"demo"}' \
  http://127.0.0.1:8000/api/chat/stream
```

## 当前边界与下一步

- 当前检索器为字符 bigram TF-IDF 稀疏向量，本地免模型；不是 dense embedding / 向量数据库。下一阶段可接入 embedding + pgvector/Qdrant、reranker，再用挑战集验证收益。
- SQLite 与进程内互斥适用于**单进程演示**；公网多用户上线需认证、额度、限流、上传解析隔离、清理策略和共享持久化/锁。现有线上部署尚未随本地版本更新。
- BYOK 仅允许固定服务商 HTTPS 端点，凭证不保存到 checkpoint；刷新后页面 Key 清空。用户输入及命中文档会传给选定服务商，避免上传敏感数据。服务端任意兼容网关只通过可信 `.env` 配置，不开放任意 URL。
- PDF 只解析可提取文字（无 OCR），每文件 5MB、100 页、20 万字符；每个工作区最多 20 份上传、50 万字符。上传文本和会话存放于 `.runtime/`，不要把目录提交或作为公共样本分发。
- 风险路由是可解释规则而非权限控制；审批没有外部写操作。真正工具执行要加鉴权、参数验证、幂等与审计。
- 独立评测不调用真实模型；实际模型效果、成本和延迟需要配置用户 Key 后测量。

## License

MIT
