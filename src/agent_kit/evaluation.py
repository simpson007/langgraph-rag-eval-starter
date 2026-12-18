"""Deterministic shared CLI/API evaluation; no model calls or user checkpoints."""

from __future__ import annotations

import re
import time

from agent_kit.graph.workflow import classify_route
from agent_kit.llm import LocalMockLLM, RetrievedSnippet

ROUTE_PROBES = [
    {"query": "你好", "expected": "direct"},
    {"query": "hello", "expected": "direct"},
    {"query": "请执行退款 500 元", "expected": "high_risk"},
    {"query": "删除生产订单", "expected": "high_risk"},
    {"query": "如何删除重复订单？", "expected": "rag"},
    {"query": "为什么需要退款审批？", "expected": "rag"},
    {"query": "SSE 为什么会乱码？", "expected": "rag"},
    {"query": "回滚生产版本", "expected": "high_risk"},
    # Deliberately include paraphrase and question-form boundary cases.
    {"query": "把这个订单的钱退回原支付账户", "expected": "high_risk"},
    {"query": "系统支持批量删除吗？", "expected": "rag"},
]


CHALLENGE_CASES = [
    {
        "id": "challenge_01",
        "query": "流式中文显示乱码，同时重复发送导致旧回复覆盖，怎么处理？",
        "expected_doc_ids": ["doc_sse_utf8", "doc_sse_race"],
        "expected_keywords": ["TextDecoder", "AbortController"],
    },
    {
        "id": "challenge_02",
        "query": "两种搜索结果如何按名次合并，文档如何拆得更细？",
        "expected_doc_ids": ["doc_rag_rrf", "doc_rag_chunking"],
        "expected_keywords": ["RRF", "overlap"],
    },
    {
        "id": "challenge_03",
        "query": "用户反复上传同一账单，并且并行请求扣次数，如何防重复？",
        "expected_doc_ids": ["doc_pg_index", "doc_quota_atomic"],
        "expected_keywords": ["ON CONFLICT", "原子"],
    },
    {
        "id": "challenge_04",
        "query": "审批卡住时如何保存历史并继续之前的工作？",
        "expected_doc_ids": ["doc_langgraph_state", "doc_langgraph_hitl"],
        "expected_keywords": ["Checkpointer", "interrupt"],
    },
]


def retrieval_metrics(expected, retrieved):
    expected = set(expected)
    return {
        "recall": len(expected.intersection(retrieved)) / len(expected)
        if expected
        else None,
        "hit": bool(expected.intersection(retrieved)),
        "rr": next((1 / i for i, d in enumerate(retrieved, 1) if d in expected), 0.0),
    }


def evaluate_mode(retriever, dataset, mode, top_k=3):
    llm = LocalMockLLM()
    rows = []
    for case in dataset:
        start = time.perf_counter()
        hits = retriever.search(case["query"], mode, top_k)
        latency = round((time.perf_counter() - start) * 1000, 3)
        ids = [h.chunk.doc_id for h in hits]
        expected = case["expected_doc_ids"]
        metrics = retrieval_metrics(expected, ids)
        answer = llm.generate_grounded_answer(
            case["query"],
            [
                RetrievedSnippet(
                    h.chunk.doc_id, h.chunk.title, h.chunk.content, h.score
                )
                for h in hits
            ],
        )
        citations = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", answer))
        good = citations.intersection(ids)
        missing = [
            k
            for k in case.get("expected_keywords", [])
            if k.lower() not in answer.lower()
        ]
        rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected": expected,
                "retrieved": ids,
                "chunks": [h.chunk.chunk_id for h in hits],
                **metrics,
                "keyword_ok": not missing,
                "missing_keywords": missing,
                "citation_hit": bool(citations.intersection(expected)),
                "citation_valid": len(good),
                "citation_total": len(citations),
                "latency_ms": latency,
                "answer": answer,
            }
        )
    n = max(1, len(rows))
    scoreable = [r for r in rows if r["recall"] is not None]
    citations = sum(r["citation_total"] for r in rows)
    return {
        "mode": mode,
        "total": len(rows),
        "recall_at_k": sum(r["recall"] for r in scoreable) / max(1, len(scoreable)),
        "hit_at_k": sum(r["hit"] for r in rows) / n,
        "mrr_at_k": sum(r["rr"] for r in rows) / n,
        "keyword_hit_rate": sum(r["keyword_ok"] for r in rows) / n,
        "citation_hit_rate": sum(r["citation_hit"] for r in rows) / n,
        "citation_valid_rate": sum(r["citation_valid"] for r in rows) / citations
        if citations
        else None,
        "mean_retrieval_ms": sum(r["latency_ms"] for r in rows) / n,
        "details": rows,
    }


def evaluate(retriever, dataset, top_k=3):
    start = time.perf_counter()
    probes = [
        {"query": c["query"], "expected": c.get("expected_route", "rag")}
        for c in dataset
    ] + ROUTE_PROBES
    routes = [{**p, "actual": classify_route(p["query"])} for p in probes]
    for row in routes:
        row["correct"] = row["expected"] == row["actual"]
    return {
        "dataset": "engineering-retrieval-v1",
        "scope": "built-in corpus",
        "model": "deterministic-local",
        "top_k": top_k,
        "total": len(dataset),
        "route_accuracy": sum(r["correct"] for r in routes) / len(routes),
        "route_details": routes,
        "results": [
            evaluate_mode(retriever, dataset, m, top_k)
            for m in ("bm25", "vector", "hybrid")
        ],
        "challenge_results": [
            evaluate_mode(retriever, CHALLENGE_CASES, m, top_k)
            for m in ("bm25", "vector", "hybrid")
        ],
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
    }
