from pathlib import Path

from agent_kit.graph.workflow import AgentWorkflow
from agent_kit.rag.retriever import HybridRetriever


CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "corpus.json"


def make_workflow(relevance_threshold: float = 0.015) -> AgentWorkflow:
    retriever = HybridRetriever.from_corpus_file(CORPUS_PATH, rrf_k=60)
    return AgentWorkflow(retriever=retriever, relevance_threshold=relevance_threshold, max_rewrites=2)


def test_direct_route_for_greeting():
    wf = make_workflow()
    res = wf.invoke("你好", thread_id="t-direct")
    assert res["status"] == "completed"
    assert res["route"] == "direct"
    assert res["citations"] == []
    assert "router:direct" in res["trace"]


def test_rag_route_returns_grounded_citations():
    wf = make_workflow()
    res = wf.invoke("LangGraph 里怎么做高风险人工审批恢复？", thread_id="t-rag")
    assert res["status"] == "completed"
    assert res["route"] == "rag"
    assert "doc_langgraph_hitl" in res["citations"]
    assert "[doc_langgraph_hitl]" in res["answer"]


def test_self_rag_rewrite_respects_max_rewrites_cap():
    # 故意设置极高阈值触发 Self-RAG 改写，验证不会死循环且严格停在 max_rewrites=2
    wf = make_workflow(relevance_threshold=99.0)
    res = wf.invoke("一个完全不在知识库里的虚构问题 xyz987", thread_id="t-rewrite")
    assert res["status"] == "completed"
    assert res["rewrite_count"] == 2
    assert "未检索到足够相关" in res["answer"]


def test_hitl_interrupt_and_resume_approve_and_reject():
    wf = make_workflow()

    # 1. 审批通过路径
    paused = wf.invoke("请执行退款操作，订单号 ORD-2026-01", thread_id="t-hitl-approve")
    assert paused["status"] == "interrupted"
    assert paused["interrupt"]["risk_level"] == "HIGH"

    resumed_ok = wf.resume(thread_id="t-hitl-approve", approved=True, reviewer="alice", note="已核验工单")
    assert resumed_ok["status"] == "completed"
    assert "已通过人工审批" in resumed_ok["answer"]
    assert "alice" in resumed_ok["answer"]

    # 2. 审批拒绝路径
    paused_reject = wf.invoke("删除测试环境全部用户表数据", thread_id="t-hitl-reject")
    assert paused_reject["status"] == "interrupted"

    resumed_no = wf.resume(thread_id="t-hitl-reject", approved=False, reviewer="bob", note="高危操作禁止")
    assert resumed_no["status"] == "completed"
    assert "已被人工拒绝" in resumed_no["answer"]
    assert "未产生任何数据变更" in resumed_no["answer"]
