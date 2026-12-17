from __future__ import annotations

from typing import Any, Literal, TypedDict


RouteType = Literal["direct", "rag", "high_risk"]


class AgentState(TypedDict, total=False):
    query: str
    effective_query: str
    route: RouteType
    retrieved_docs: list[dict[str, Any]]
    top_score: float
    is_relevant: bool
    rewrite_count: int
    max_rewrites: int
    pending_action: dict[str, Any]
    approval_decision: dict[str, Any]
    answer: str
    citations: list[str]
    trace: list[str]
