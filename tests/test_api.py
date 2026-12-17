from fastapi.testclient import TestClient

from agent_kit.api.app import create_app


def test_healthz_and_chat_endpoint():
    client = TestClient(create_app())

    h = client.get("/healthz")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    resp = client.post("/api/chat", json={"query": "PostgreSQL 导入账单如何去重？", "thread_id": "api-rag-1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert "doc_pg_index" in body["citations"]


def test_hitl_api_interrupt_and_resume_flow():
    client = TestClient(create_app())

    first = client.post("/api/chat", json={"query": "请执行退款 500 元", "thread_id": "api-hitl-1"})
    assert first.status_code == 200
    assert first.json()["status"] == "interrupted"

    second = client.post(
        "/api/chat/resume",
        json={"thread_id": "api-hitl-1", "approved": True, "reviewer": "ops-lead"},
    )
    assert second.status_code == 200
    assert second.json()["status"] == "completed"
    assert "已通过人工审批" in second.json()["answer"]


def test_sse_stream_endpoint():
    client = TestClient(create_app())
    with client.stream("POST", "/api/chat/stream", json={"query": "RRF 混合检索为什么有效？"}) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw = "".join(resp.iter_text())

    assert "event: meta" in raw
    assert "doc_rag_rrf" in raw
    assert "data: [DONE]" in raw
