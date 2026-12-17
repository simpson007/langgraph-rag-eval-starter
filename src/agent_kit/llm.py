from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from agent_kit.config import Settings, settings as default_settings


@dataclass
class RetrievedSnippet:
    doc_id: str
    title: str
    content: str
    score: float


class LLMProvider(Protocol):
    def generate_grounded_answer(self, query: str, snippets: list[RetrievedSnippet]) -> str: ...
    def rewrite_query(self, query: str, attempt: int) -> str: ...
    def direct_answer(self, query: str) -> str: ...


class LocalMockLLM:
    """
    零 API Key 确定性本地 LLM 适配器。
    严格基于检索上下文组织带 [doc_id] 引用的回答，确保本地调试、CI 单测与离线评测可复现。
    """

    def generate_grounded_answer(self, query: str, snippets: list[RetrievedSnippet]) -> str:
        if not snippets:
            return "知识库中未检索到足够相关的参考文档，建议补充更具体的技术关键词后重试。"

        top = snippets[:2]
        lines = [f"结合知识库检索结果，针对「{query}」的工程要点如下："]
        for item in top:
            lines.append(f"- **{item.title}** [{item.doc_id}]：{item.content}")
        return "\n".join(lines)

    def rewrite_query(self, query: str, attempt: int) -> str:
        # 轻量同义词/术语扩展，模拟 Self-RAG 查询改写
        expansions = {
            "乱码": "UTF-8 TextDecoder stream",
            "串流": "AbortController requestId 竞态",
            "审批": "LangGraph interrupt Command HITL",
            "成环": "React Flow DFS Kahn DAG",
            "去重": "PostgreSQL SHA-256 ON CONFLICT",
            "超扣": "配额 原子更新 Lua",
        }
        extras = [v for k, v in expansions.items() if k in query]
        if extras:
            return f"{query} {' '.join(extras)}"
        return f"{query} 工程实践 核心方案 (rewrite-{attempt})"

    def direct_answer(self, query: str) -> str:
        return (
            f"你好，我是基于 LangGraph 构建的工程助手。收到你的消息：「{query}」。"
            "你可以直接询问 SSE、RAG、LangGraph、数据库或安全架构问题，也可以发起如「执行退款 / 删除测试数据」之类的高风险操作来体验 HITL 人工审批流程。"
        )


class OpenAICompatibleLLM:
    """支持任意 OpenAI 兼容接口（OpenAI / DeepSeek / 通义 / 本地 vLLM）。"""

    def __init__(self, cfg: Settings) -> None:
        self._cfg = cfg

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self._cfg.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._cfg.openai_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    def generate_grounded_answer(self, query: str, snippets: list[RetrievedSnippet]) -> str:
        context = "\n\n".join(
            f"[{s.doc_id}] {s.title}\n{s.content}" for s in snippets[:3]
        )
        system = (
            "你是一名严谨的资深全栈与 AI 工程助手。"
            "只能依据给定参考片段作答，每条结论末尾用 [doc_id] 标注引用来源；"
            "如果上下文不足以回答，明确说明不要编造。"
        )
        return self._chat(system, f"参考文档：\n{context}\n\n问题：{query}")

    def rewrite_query(self, query: str, attempt: int) -> str:
        system = "你是 RAG 查询改写器。将用户问题改写为更适合技术文档检索的关键词短语，只输出改写后的查询。"
        return self._chat(system, f"第 {attempt} 次改写原问题：{query}")

    def direct_answer(self, query: str) -> str:
        system = "你是友好的技术助手，简洁直接地回复用户的日常问候或一般性问题。"
        return self._chat(system, query)


def create_llm_provider(cfg: Settings | None = None) -> LLMProvider:
    active = cfg or default_settings
    if active.llm_mode.lower() == "openai" and active.openai_api_key:
        return OpenAICompatibleLLM(active)
    return LocalMockLLM()
