# 工程设计与面试证据

## 学习内容 → 工程产物

基于《2026 大模型全栈面试通关与工程实战宝典》的相关章节整理工程任务，不复制课程全文。重点对齐 RAG 切片与融合、检索与生成评测、LangGraph 状态管理、HITL、流式通信与工作区隔离。

| 学习要点 | 实现证据 | 面试时要讲清的取舍 |
|---|---|---|
| RAG Chunk / RRF | `rag/chunker.py`、`rag/retriever.py`、Knowledge 查分 | k=60 融合候选排名；分数不归一化，RRF 不代表概率；字符切片不等于 Token 切片，TF-IDF 不是 dense embedding |
| 召回自检、Query Rewrite | `graph/workflow.py` 的 `retrieve/grade_docs/rewrite_query` | 用可解释但未校准的 cosine 阈值，最多 2 次改写；下阶段求真实验证集、分布分析和语义 grader |
| 原生图与 Checkpointer | `state.py`、SQLiteSaver、`thread_id` | checkpoint 保存状态，不自动解决身份、授权或业务幂等；Cookie 命名空间仅演示 |
| HITL | `high_risk_approval` + `interrupt` + `Command(resume=...)` | interrupt 返回后节点可能重放；不要在 interrupt 前产生副作用，后置审批编号校验、幂等操作及真正授权才可接真实工具 |
| SSE / 流式竞态 | `llm.py`、`api/app.py`、`ui.js` | 上游 delta → custom stream → SSE → TextDecoder；多字节与帧边界独立；AbortController、请求身份与有界队列 |
| RAG 评测 | `evaluation.py`、`eval/run_eval.py`、看板 | Recall 是集合覆盖，Hit 是任一命中，MRR 是首相关 chunk 的倒数排名；引用合法性不等于语义证据成立 |

## 关键缺陷修复（升级前 → 升级后）

1. 完整生成后切片伪流式 → 上游真正增量；Mock 仍确定性但明确标记。测试用阻塞模型验证第一片输出早于生成结束。
2. RRF 分数直接做相关性阈值 → 直接使用候选 TF-IDF 余弦信号；这个信号依旧只是启发式，没有冒充概率。
3. 内存 Snapshot + 无消息历史 → SQLite 检查点、最近 40 条已完成消息、下一轮检索扩展 + 真实 LLM 最近 8 条消息上下文。
4. 单个全局 thread 名称 → 随机工作区 Cookie + 内部 `workspace:thread` ID，隔离同名会话与上传文档。
5. Groundedness 名称笼统、Recall 实际是 hit → 明确文档集合 Recall、MRR、Hit、引用合法率/标准引用命中、关键词覆盖；补充多文档挑战集和误路由案例。

## 可在面试现场复现的自测

```bash
.venv/bin/pytest -q
.venv/bin/python eval/run_eval.py
```

- 验证上游流请求参数、错误脱敏、首片输出时机（模拟 HTTP，无外部真实 API 凭证）。
- 重建 App 实例后同一 Cookie 恢复会话、消息、审批；另一个 Cookie 读不到该会话。
- 测试重复同内容上传去重、PDF 页码、格式限制、分数公式、删除与隔离。
- 基准 20 题 + 双相关文档诊断集 + 路由探针。挑战集分数低是下一轮迭代证据，不调整数据掩盖失败。

## 简历项目描述（基于真实实现）

**Agent Workbench｜大模型应用全栈 / RAG + LangGraph**

- 独立搭建 FastAPI + LangGraph 可观测 AI Agent 演练台，支持 OpenAI 兼容模型 BYOK、原生 SSE 增量输出、请求取消与节点级运行轨迹，打通从模型服务到前端交互的完整链路。
- 实现 BM25 + 字符 TF-IDF + RRF 混合检索、在线 Markdown/PDF/TXT 切片入库及来源溯源；构建 20 道基线、4 道多文档挑战集，统一 CLI 与前端的 Recall@K、MRR 评测口径，定位词法召回局限。
- 使用 SQLite Checkpointer 实现多轮、会话隔离、审批挂起与重启恢复；有界查询改写并对弱证据提示信息补充，建立可复现的回归测试与失效样例。

注意：写清个人项目、实际技术与样本规模，不宣称商业用户量、生产 SLA 或未测过的神经 embedding 性能、真实模型延迟。若岗位主攻高级前端，优先讲 Real SSE、请求竞态、UI 状态同步，再讲 Agent/RAG 后端。

## 下一阶段面试增量

1. 引入真实 dense embedding 与可选 reranker，使用挑战集做 ablation 对照（相同语料、相同 K、P50/P95 耗时）。
2. 真实模型生成质量评测：准备事实级标注、人工核验或 LLM judge 双重校验，记录 provider、模型、参数、token 消耗和失败率。
3. 面向共享服务加认证、Postgres checkpoint、分布式锁、租户额度/限流、结构化日志和业务工具幂等键。没有这些之前保持本地演示范围。
