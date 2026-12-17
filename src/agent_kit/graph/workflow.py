from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent_kit.graph.state import AgentState, RouteType
from agent_kit.llm import LLMProvider, RetrievedSnippet, create_llm_provider
from agent_kit.rag.retriever import HybridRetriever

HIGH_RISK_KEYWORDS = ("退款", "删除", "清空", "删库", "回滚生产", "发布生产", "refund", "delete", "drop")
GREETING_KEYWORDS = ("你好", "您好", "hi", "hello", "嗨", "在吗", "你是谁")


def classify_route(query: str) -> RouteType:
    lowered = query.strip().lower()
    if any(k in lowered for k in HIGH_RISK_KEYWORDS):
        return "high_risk"
    if len(lowered) <= 12 and any(k in lowered for k in GREETING_KEYWORDS):
        return "direct"
    return "rag"


class AgentWorkflow:
    """
    基于 LangGraph StateGraph 的有状态 Agent：
    - 意图路由（direct / rag / high_risk）
    - Self-RAG 检索自检 + 有限次查询重写（防死循环）
    - 高风险工具调用原生 interrupt() + MemorySaver Checkpointer 人工审批恢复
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider | None = None,
        relevance_threshold: float = 0.015,
        max_rewrites: int = 2,
    ) -> None:
        self.retriever = retriever
        self.llm = llm or create_llm_provider()
        self.relevance_threshold = relevance_threshold
        self.max_rewrites = max_rewrites
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("router", self._node_router)
        builder.add_node("direct_reply", self._node_direct_reply)
        builder.add_node("retrieve", self._node_retrieve)
        builder.add_node("grade_docs", self._node_grade_docs)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("generate", self._node_generate)
        builder.add_node("high_risk_approval", self._node_high_risk_approval)

        builder.add_edge(START, "router")
        builder.add_conditional_edges(
            "router",
            self._route_selector,
            {
                "direct": "direct_reply",
                "rag": "retrieve",
                "high_risk": "high_risk_approval",
            },
        )
        builder.add_edge("direct_reply", END)
        builder.add_edge("high_risk_approval", END)

        builder.add_edge("retrieve", "grade_docs")
        builder.add_conditional_edges(
            "grade_docs",
            self._after_grade_selector,
            {
                "generate": "generate",
                "rewrite": "rewrite_query",
            },
        )
        builder.add_edge("rewrite_query", "retrieve")
        builder.add_edge("generate", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _node_router(self, state: AgentState) -> AgentState:
        query = state["query"]
        route = classify_route(query)
        trace = list(state.get("trace", []))
        trace.append(f"router:{route}")
        return {
            "effective_query": query,
            "route": route,
            "rewrite_count": 0,
            "max_rewrites": state.get("max_rewrites", self.max_rewrites),
            "trace": trace,
        }

    @staticmethod
    def _route_selector(state: AgentState) -> RouteType:
        return state["route"]

    def _node_direct_reply(self, state: AgentState) -> AgentState:
        trace = list(state.get("trace", []))
        trace.append("direct_reply")
        return {
            "answer": self.llm.direct_answer(state["query"]),
            "citations": [],
            "trace": trace,
        }

    def _node_retrieve(self, state: AgentState) -> AgentState:
        q = state.get("effective_query") or state["query"]
        hits = self.retriever.search(q, mode="hybrid", top_k=3)
        docs = [
            {
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "content": h.chunk.content,
                "score": round(h.score, 6),
            }
            for h in hits
        ]
        top_score = hits[0].score if hits else 0.0
        trace = list(state.get("trace", []))
        trace.append(f"retrieve(hits={len(docs)},top={top_score:.4f})")
        return {
            "retrieved_docs": docs,
            "top_score": top_score,
            "trace": trace,
        }

    def _node_grade_docs(self, state: AgentState) -> AgentState:
        top_score = state.get("top_score", 0.0)
        is_relevant = bool(state.get("retrieved_docs")) and top_score >= self.relevance_threshold
        trace = list(state.get("trace", []))
        trace.append(f"grade(relevant={is_relevant})")
        return {
            "is_relevant": is_relevant,
            "trace": trace,
        }

    @staticmethod
    def _after_grade_selector(state: AgentState) -> str:
        if state.get("is_relevant"):
            return "generate"
        if state.get("rewrite_count", 0) < state.get("max_rewrites", 2):
            return "rewrite"
        return "generate"

    def _node_rewrite_query(self, state: AgentState) -> AgentState:
        next_count = state.get("rewrite_count", 0) + 1
        rewritten = self.llm.rewrite_query(state["query"], attempt=next_count)
        trace = list(state.get("trace", []))
        trace.append(f"rewrite#{next_count}")
        return {
            "effective_query": rewritten,
            "rewrite_count": next_count,
            "trace": trace,
        }

    def _node_generate(self, state: AgentState) -> AgentState:
        docs = state.get("retrieved_docs", [])
        is_relevant = state.get("is_relevant", False)
        snippets = (
            [
                RetrievedSnippet(
                    doc_id=d["doc_id"],
                    title=d["title"],
                    content=d["content"],
                    score=d["score"],
                )
                for d in docs
            ]
            if is_relevant
            else []
        )
        answer = self.llm.generate_grounded_answer(state["query"], snippets)
        citations = sorted({s.doc_id for s in snippets[:2]})
        trace = list(state.get("trace", []))
        trace.append("generate")
        return {
            "answer": answer,
            "citations": citations,
            "trace": trace,
        }

    def _node_high_risk_approval(self, state: AgentState) -> AgentState:
        action_payload = {
            "action": "execute_high_risk_operation",
            "query": state["query"],
            "risk_level": "HIGH",
            "message": "检测到高风险写操作，需人工审批后才能继续执行。",
        }
        # 触发 LangGraph 原生中断，保存 Checkpoint 并等待人工 Command(resume=...)
        decision = interrupt(action_payload)
        approved = bool(isinstance(decision, dict) and decision.get("approved"))
        reviewer = decision.get("reviewer", "operator") if isinstance(decision, dict) else "operator"
        note = decision.get("note", "") if isinstance(decision, dict) else ""

        trace = list(state.get("trace", []))
        trace.append(f"hitl:{'approved' if approved else 'rejected'}")

        if approved:
            answer = (
                f"已通过人工审批（审批人：{reviewer}），安全执行高风险操作：「{state['query']}」。"
                + (f" 备注：{note}" if note else "")
            )
        else:
            answer = (
                f"高风险操作已被人工拒绝（审批人：{reviewer}），未产生任何数据变更。"
                + (f" 原因：{note}" if note else "")
            )

        return {
            "pending_action": action_payload,
            "approval_decision": {"approved": approved, "reviewer": reviewer, "note": note},
            "answer": answer,
            "citations": [],
            "trace": trace,
        }

    def invoke(self, query: str, thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke({"query": query}, config=config)
        return self._format_output(result, thread_id)

    def resume(
        self,
        thread_id: str,
        approved: bool,
        reviewer: str = "operator",
        note: str = "",
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(
            Command(resume={"approved": approved, "reviewer": reviewer, "note": note}),
            config=config,
        )
        return self._format_output(result, thread_id)

    @staticmethod
    def _format_output(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", first)
            return {
                "thread_id": thread_id,
                "status": "interrupted",
                "interrupt": payload,
                "answer": "",
                "citations": [],
                "trace": result.get("trace", []),
            }
        return {
            "thread_id": thread_id,
            "status": "completed",
            "interrupt": None,
            "answer": result.get("answer", ""),
            "citations": result.get("citations", []),
            "route": result.get("route"),
            "rewrite_count": result.get("rewrite_count", 0),
            "trace": result.get("trace", []),
        }
