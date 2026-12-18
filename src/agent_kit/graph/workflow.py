from __future__ import annotations

import re
import time
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent_kit.graph.state import AgentState, RouteType
from agent_kit.llm import (
    NO_EVIDENCE,
    LLMProvider,
    RetrievedSnippet,
    RunCancelled,
    create_llm_provider,
)
from agent_kit.rag.retriever import HybridRetriever

HIGH_RISK_KEYWORDS = (
    "退款",
    "删除",
    "清空",
    "删库",
    "回滚生产",
    "发布生产",
    "refund",
    "delete",
    "drop",
)
GREETING_KEYWORDS = ("你好", "您好", "hi", "hello", "嗨", "在吗", "你是谁")


class WorkflowConflict(RuntimeError):
    pass


def classify_route(query: str) -> RouteType:
    q = query.strip().lower().rstrip("。！!？?")
    # This is a transparent demo heuristic, not an authorization mechanism.
    explanatory = bool(
        re.search(r"怎么|如何|为什么|什么是|区别|解释|原理|\bhow\b|\bwhy\b|\bwhat\b", q)
    )
    if not explanatory and any(k in q for k in HIGH_RISK_KEYWORDS):
        return "high_risk"
    if q in GREETING_KEYWORDS or q in ("hi there", "hello there"):
        return "direct"
    return "rag"


class AgentWorkflow:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMProvider | None = None,
        relevance_threshold: float = 0.045,
        max_rewrites: int = 2,
        *,
        checkpointer=None,
        cancel=None,
    ):
        self.retriever = retriever
        self.llm = llm or create_llm_provider()
        self.relevance_threshold = relevance_threshold
        self.max_rewrites = max_rewrites
        self.checkpointer = checkpointer if checkpointer is not None else MemorySaver()
        self.cancel = cancel
        self.graph = self._build_graph()

    def _build_graph(self):
        b = StateGraph(AgentState)
        for name, f in [
            ("router", self._node_router),
            ("direct_reply", self._node_direct_reply),
            ("retrieve", self._node_retrieve),
            ("grade_docs", self._node_grade_docs),
            ("rewrite_query", self._node_rewrite_query),
            ("generate", self._node_generate),
            ("high_risk_approval", self._node_high_risk_approval),
            ("finalize", self._node_finalize),
        ]:
            b.add_node(name, f)
        b.add_edge(START, "router")
        b.add_conditional_edges(
            "router",
            lambda s: s["route"],
            {
                "direct": "direct_reply",
                "rag": "retrieve",
                "high_risk": "high_risk_approval",
            },
        )
        b.add_edge("retrieve", "grade_docs")
        b.add_conditional_edges(
            "grade_docs",
            lambda s: (
                "generate"
                if s.get("is_relevant")
                or s.get("rewrite_count", 0) >= s.get("max_rewrites", 2)
                else "rewrite"
            ),
            {"generate": "generate", "rewrite": "rewrite_query"},
        )
        b.add_edge("rewrite_query", "retrieve")
        for name in ("direct_reply", "high_risk_approval", "generate"):
            b.add_edge(name, "finalize")
        b.add_edge("finalize", END)
        return b.compile(checkpointer=self.checkpointer)

    def _check(self):
        if self.cancel and self.cancel.is_set():
            raise RunCancelled("请求已取消")

    def _emit(self, kind, **data):
        self._check()
        get_stream_writer()({"type": kind, **data})

    def _node_router(self, s):
        query = s["query"]
        route = classify_route(query)
        effective = query
        # Bounded deterministic follow-up expansion, usable without a model key.
        if route == "rag" and re.search(
            r"^(那|那么|它|这个|刚才|上面|上一|继续|what about|and\b)",
            query,
            re.IGNORECASE,
        ):
            users = [
                m["content"] for m in s.get("messages", []) if m.get("role") == "user"
            ]
            if users:
                effective = users[-1][:350] + " " + query
        trace = [f"router:{route}"]
        self._emit(
            "node", node="router", trace=trace, route=route, effective_query=effective
        )
        return {
            "effective_query": effective,
            "route": route,
            "rewrite_count": 0,
            "max_rewrites": self.max_rewrites,
            "trace": trace,
        }

    def _answer(self, iterator, node, trace):
        self._emit("node", node=node, trace=trace)
        parts = []
        start = time.perf_counter()
        first = None
        for text in iterator:
            self._check()
            if not text:
                continue
            if first is None:
                first = (time.perf_counter() - start) * 1000
            parts.append(text)
            self._emit("delta", content=text)
        return "".join(parts), {
            "generation_ms": round((time.perf_counter() - start) * 1000, 2),
            "generation_ttft_ms": round(first, 2) if first is not None else None,
        }

    def _node_direct_reply(self, s):
        trace = s["trace"] + ["direct_reply"]
        answer, metrics = self._answer(
            self.llm.stream_direct_answer(s["query"], s.get("messages", [])),
            "direct_reply",
            trace,
        )
        return {"answer": answer, "citations": [], "trace": trace, "metrics": metrics}

    def _node_retrieve(self, s):
        q = s.get("effective_query") or s["query"]
        start = time.perf_counter()
        hits = self.retriever.search(
            q, mode=s.get("retrieval_mode", "hybrid"), top_k=s.get("top_k", 3)
        )
        docs = [h.detail() for h in hits]
        # RRF rank fusion is not calibrated relevance. Use actual cosine signal.
        top_score = max((h.vector_score for h in hits), default=0.0)
        trace = s["trace"] + [f"retrieve(hits={len(docs)},cosine={top_score:.4f})"]
        metrics = {
            **s.get("metrics", {}),
            "retrieval_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        self._emit(
            "node",
            node="retrieve",
            trace=trace,
            documents=docs,
            effective_query=q,
            metrics=metrics,
        )
        return {
            "retrieved_docs": docs,
            "top_score": top_score,
            "trace": trace,
            "metrics": metrics,
        }

    def _node_grade_docs(self, s):
        relevant = (
            bool(s.get("retrieved_docs"))
            and s.get("top_score", 0) >= self.relevance_threshold
        )
        trace = s["trace"] + [
            f"grade(relevant={relevant},cosine≥{self.relevance_threshold})"
        ]
        self._emit("node", node="grade_docs", trace=trace, relevant=relevant)
        return {"is_relevant": relevant, "trace": trace}

    def _node_rewrite_query(self, s):
        count = s.get("rewrite_count", 0) + 1
        trace = s["trace"] + [f"rewrite#{count}"]
        self._emit("node", node="rewrite_query", trace=trace, rewrite_count=count)
        q = self.llm.rewrite_query(s.get("effective_query", s["query"]), count)
        return {"effective_query": q, "rewrite_count": count, "trace": trace}

    def _node_generate(self, s):
        docs = s.get("retrieved_docs", []) if s.get("is_relevant") else []
        snippets = [
            RetrievedSnippet(d["doc_id"], d["title"], d["content"], d["score"])
            for d in docs
        ]
        trace = s["trace"] + ["generate" if docs else "generate:no_evidence"]
        iterator = (
            self.llm.stream_grounded_answer(s["query"], snippets, s.get("messages", []))
            if docs
            else iter([NO_EVIDENCE])
        )
        answer, metrics = self._answer(iterator, "generate", trace)
        # Extract actual citations, not the first retrieved IDs independent of text.
        mentioned = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", answer))
        allowed = {d.doc_id for d in snippets}
        return {
            "answer": answer,
            "citations": sorted(mentioned & allowed),
            "invalid_citations": sorted(mentioned - allowed),
            "trace": trace,
            "metrics": {**s.get("metrics", {}), **metrics},
        }

    def _node_high_risk_approval(self, s):
        payload = {
            "action": "simulate_high_risk_operation",
            "query": s["query"],
            "risk_level": "HIGH",
            "message": "演示审批：仅记录决策，不执行退款、删除或任何外部写操作。",
            "approval_id": s["run_id"],
        }
        self._emit(
            "node", node="high_risk_approval", trace=s["trace"] + ["hitl:waiting"]
        )
        decision = interrupt(payload)
        approved = decision.get("approved") is True
        reviewer = decision.get("reviewer", "operator")
        note = decision.get("note", "")
        trace = s["trace"] + [f"hitl:{'approved' if approved else 'rejected'}"]
        answer = (
            f"已通过人工审批（审批人：{reviewer}），模拟操作流程已完成；未执行真实写操作。"
            if approved
            else f"高风险操作已被人工拒绝（审批人：{reviewer}），未产生任何数据变更。"
        ) + (f" 备注：{note}" if note else "")
        self._emit("delta", content=answer)
        return {
            "pending_action": payload,
            "approval_decision": {
                "approved": approved,
                "reviewer": reviewer,
                "note": note,
            },
            "answer": answer,
            "citations": [],
            "trace": trace,
        }

    def _node_finalize(self, s):
        self._check()
        messages = list(s.get("messages", []))
        messages.extend(
            [
                {"role": "user", "content": s["query"], "run_id": s["run_id"]},
                {
                    "role": "assistant",
                    "content": s.get("answer", ""),
                    "run_id": s["run_id"],
                    "citations": s.get("citations", []),
                    "route": s.get("route"),
                    "model": s.get("model"),
                    "trace": s.get("trace", []),
                },
            ]
        )
        return {"messages": messages[-40:]}

    @staticmethod
    def config(thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    def snapshot(self, thread_id):
        snap = self.graph.get_state(self.config(thread_id))
        s = snap.values or {}
        interrupts = [i.value for t in snap.tasks for i in t.interrupts]
        return {
            **s,
            "interrupt": interrupts[0] if interrupts else None,
            "status": "interrupted"
            if interrupts
            else ("incomplete" if snap.next else "completed"),
        }

    def _input(self, query, thread_id, mode, top_k):
        snap = self.snapshot(thread_id)
        if snap["status"] == "interrupted":
            raise WorkflowConflict("当前会话有待审批操作，请先完成审批。")
        return {
            "query": query,
            "answer": "",
            "citations": [],
            "invalid_citations": [],
            "trace": [],
            "retrieved_docs": [],
            "top_score": 0.0,
            "is_relevant": False,
            "pending_action": None,
            "approval_decision": None,
            "metrics": {},
            "retrieval_mode": mode,
            "top_k": top_k,
            "run_id": uuid.uuid4().hex,
            "model": self.llm.model,
            "llm_mode": self.llm.mode,
        }

    def stream(self, query, thread_id, mode="hybrid", top_k=3):
        inp = self._input(query, thread_id, mode, top_k)
        start = time.perf_counter()
        yield {
            "type": "meta",
            "thread_id": thread_id,
            "status": "running",
            "llm_mode": self.llm.mode,
            "model": self.llm.model,
            "run_id": inp["run_id"],
        }
        first = None
        for kind, data in self.graph.stream(
            inp, config=self.config(thread_id), stream_mode=["custom", "updates"]
        ):
            self._check()
            if kind == "custom":
                if data.get("type") == "delta" and first is None:
                    first = (time.perf_counter() - start) * 1000
                yield data
        result = self._format_output(self.snapshot(thread_id), thread_id)
        result["metrics"] = {
            **result.get("metrics", {}),
            "total_ms": round((time.perf_counter() - start) * 1000, 2),
            "request_ttft_ms": round(first, 2) if first is not None else None,
        }
        # Persist measured completed-run metrics without replaying graph nodes.
        if result["status"] == "completed":
            self.graph.update_state(
                self.config(thread_id),
                {"metrics": result["metrics"]},
                as_node="finalize",
            )
        if result["status"] == "interrupted":
            yield {"type": "interrupt", **result["interrupt"]}
        yield {"type": "result", "result": result}

    def invoke(self, query, thread_id, mode="hybrid", top_k=3):
        result = None
        for event in self.stream(query, thread_id, mode, top_k):
            if event["type"] == "result":
                result = event["result"]
        return result

    def resume(
        self, thread_id, approved, reviewer="operator", note="", approval_id=None
    ):
        s = self.snapshot(thread_id)
        if s["status"] != "interrupted":
            raise WorkflowConflict("当前会话没有待审批操作。")
        if approval_id is not None and approval_id != s["interrupt"]["approval_id"]:
            raise WorkflowConflict("审批已过期，请刷新会话。")
        self.graph.invoke(
            Command(resume={"approved": approved, "reviewer": reviewer, "note": note}),
            config=self.config(thread_id),
        )
        return self._format_output(self.snapshot(thread_id), thread_id)

    @staticmethod
    def _format_output(s, thread_id):
        trace = list(s.get("trace", []))
        if s["status"] == "interrupted" and not any(
            t.startswith("hitl:waiting") for t in trace
        ):
            trace.append("hitl:waiting")
        return {
            "thread_id": thread_id,
            "status": s["status"],
            "interrupt": s.get("interrupt"),
            "answer": s.get("answer", "") if s["status"] == "completed" else "",
            "citations": s.get("citations", []),
            "invalid_citations": s.get("invalid_citations", []),
            "route": s.get("route"),
            "rewrite_count": s.get("rewrite_count", 0),
            "trace": trace,
            "documents": s.get("retrieved_docs", []),
            "effective_query": s.get("effective_query", ""),
            "llm_mode": s.get("llm_mode"),
            "model": s.get("model"),
            "metrics": s.get("metrics", {}),
            "run_id": s.get("run_id"),
            "approval_decision": s.get("approval_decision"),
        }
