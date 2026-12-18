import json
import threading
from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agent_kit.api.app import create_app
from agent_kit.config import Settings, settings
from agent_kit.evaluation import retrieval_metrics
from agent_kit.graph.workflow import AgentWorkflow
from agent_kit.llm import LocalMockLLM, ModelError, OpenAICompatibleLLM
from agent_kit.rag.retriever import HybridRetriever


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(runtime_dir=tmp_path))


def test_persisted_history_and_workspace_isolation(tmp_path):
    first = TestClient(create_app(runtime_dir=tmp_path))
    first.get("/api/bootstrap")
    tid = first.post("/api/threads").json()["id"]
    first.post(
        "/api/chat", json={"thread_id": tid, "query": "RRF 混合检索为什么有效？"}
    ).raise_for_status()
    second = TestClient(create_app(runtime_dir=tmp_path), cookies=first.cookies)
    data = second.get(f"/api/threads/{tid}").json()
    assert len(data["messages"]) == 2 and data["metrics"]["total_ms"] >= 0
    follow = second.post(
        "/api/chat", json={"thread_id": tid, "query": "那公式是什么？"}
    ).json()
    assert "RRF 混合检索" in follow["effective_query"]
    assert len(second.get(f"/api/threads/{tid}").json()["messages"]) == 4
    outsider = TestClient(create_app(runtime_dir=tmp_path))
    assert outsider.get(f"/api/threads/{tid}").status_code == 404
    assert not outsider.get("/api/threads").json()


def test_interrupt_restart_resume_and_stale_approval(tmp_path):
    a = TestClient(create_app(runtime_dir=tmp_path))
    a.get("/api/bootstrap")
    paused = a.post("/api/chat", json={"query": "请执行退款 500 元"}).json()
    tid = paused["thread_id"]
    b = TestClient(create_app(runtime_dir=tmp_path), cookies=a.cookies)
    snap = b.get(f"/api/threads/{tid}").json()
    assert (
        snap["status"] == "interrupted"
        and snap["interrupt"]["approval_id"] == paused["interrupt"]["approval_id"]
    )
    assert (
        b.post("/api/chat", json={"query": "你好", "thread_id": tid}).status_code == 409
    )
    assert (
        b.post(
            "/api/chat/resume",
            json={"thread_id": tid, "approved": True, "approval_id": "stale"},
        ).status_code
        == 409
    )
    decision = {
        "thread_id": tid,
        "approved": False,
        "approval_id": snap["interrupt"]["approval_id"],
    }
    res = b.post("/api/chat/resume", json=decision)
    res.raise_for_status()
    assert "未产生任何数据变更" in res.json()["answer"]
    assert b.post("/api/chat/resume", json=decision).status_code == 409
    assert len(b.get(f"/api/threads/{tid}").json()["messages"]) == 2


def test_upload_compare_dedup_delete_and_isolation(tmp_path):
    a = TestClient(create_app(runtime_dir=tmp_path))
    a.get("/api/bootstrap")
    payload = {
        "file": (
            "fixture.md",
            b"# ZEBRA_QUARTZ\nUnique retrieval fixture ZEBRA_QUARTZ.",
            "text/markdown",
        )
    }
    result = a.post("/api/knowledge/upload", files=payload)
    result.raise_for_status()
    doc = result.json()["id"]
    assert a.post("/api/knowledge/upload", files=payload).json()["duplicate"]
    chunk = a.get(f"/api/knowledge/{doc}/chunks").json()["chunks"][0]
    assert chunk["source"] == "fixture.md" and chunk["start"] == 0
    compare = a.post(
        "/api/retrieval/compare", json={"query": "ZEBRA_QUARTZ", "top_k": 3}
    ).json()
    hit = compare["results"]["hybrid"][0]
    assert hit["doc_id"] == doc
    assert hit["score"] == pytest.approx(
        1 / (60 + hit["bm25_rank"]) + 1 / (60 + hit["vector_rank"])
    )
    answer = a.post("/api/chat", json={"query": "ZEBRA_QUARTZ"}).json()
    assert doc in answer["citations"]
    b = TestClient(create_app(runtime_dir=tmp_path))
    assert b.get(f"/api/knowledge/{doc}/chunks").status_code == 404
    assert b.delete(f"/api/knowledge/{doc}").status_code == 404
    assert a.delete(f"/api/knowledge/{doc}").status_code == 200
    assert a.get(f"/api/knowledge/{doc}/chunks").status_code == 404


def test_pdf_page_metadata_and_validation(client):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 700 Td (PDF fixture PDFQUARTZ) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf = BytesIO()
    writer.write(pdf)
    data = client.post(
        "/api/knowledge/upload",
        files={"file": ("manual.pdf", pdf.getvalue(), "application/pdf")},
    )
    data.raise_for_status()
    chunks = client.get(f"/api/knowledge/{data.json()['id']}/chunks").json()["chunks"]
    assert chunks[0]["page"] == 1 and "PDFQUARTZ" in chunks[0]["content"]
    assert (
        client.post(
            "/api/knowledge/upload", files={"file": ("bad.exe", b"abc")}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/knowledge/upload", files={"file": ("bad.pdf", b"not pdf")}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/knowledge/upload", files={"file": ("bad.txt", b"\xff")}
        ).status_code
        == 400
    )


def test_stream_events_before_model_completion():
    release = threading.Event()

    class BlockingModel(LocalMockLLM):
        def stream_grounded_answer(self, *args, **kwargs):
            yield "first token"
            assert release.wait(5), "stream did not yield before generation completed"
            yield " second token [doc_rag_rrf]"

    w = AgentWorkflow(
        HybridRetriever.from_corpus_file(settings.resolved_corpus_path), BlockingModel()
    )
    events = w.stream("RRF 混合检索为什么有效？", "live-test")
    for e in events:
        if e["type"] == "delta":
            assert e["content"] == "first token"
            release.set()
            break
    rest = list(events)
    assert rest[-1]["result"]["answer"] == "first token second token [doc_rag_rrf]"
    assert rest[-1]["result"]["metrics"]["request_ttft_ms"] is not None


def test_openai_sse_protocol_and_secret_not_leaked(monkeypatch):
    original = httpx.Client
    received = []

    def handler(req):
        received.append(req)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content='data: {"choices":[{"delta":{"content":"中文"}}]}\n\ndata: {"choices":[{"delta":{"content":"流式"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'.encode(),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(handler), **kw),
    )
    llm = OpenAICompatibleLLM(
        Settings(llm_mode="openai", openai_api_key="fixture-token")
    )
    assert list(llm.stream_direct_answer("hello")) == ["中文", "流式"]
    assert json.loads(received[0].content)["stream"] is True
    assert received[0].headers["authorization"] == "Bearer fixture-token"

    def error(req):
        return httpx.Response(401, content=b"fixture-token")

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(error), **kw),
    )
    with pytest.raises(ModelError) as exc:
        list(llm.stream_direct_answer("hello"))
    assert "401" in str(exc.value) and "fixture-token" not in str(exc.value)


def test_evaluation_multi_relevant_and_api(client):
    assert retrieval_metrics(["a", "b"], ["a", "a", "c"]) == {
        "recall": 0.5,
        "hit": True,
        "rr": 1.0,
    }
    result = client.post("/api/eval/run", json={"top_k": 3}).json()
    assert result["total"] == 20 and result["results"][0]["total"] == 20
    assert len(result["challenge_results"][0]["details"]) == 4
    assert 0 < result["route_accuracy"] < 1
    assert result["challenge_results"][2]["recall_at_k"] < 1
    assert len(result["route_details"]) == 30


def test_ui_and_invalid_inputs(client):
    assert "AgentWorkbench" in client.get("/").text.replace('<span class="accent">', "")
    assert client.get("/assets/ui.js").status_code == 200
    assert (
        client.post("/api/chat", json={"query": "你好", "top_k": 11}).status_code == 422
    )
    assert (
        client.post(
            "/api/chat",
            json={
                "query": "你好",
                "model_config_request": {"mode": "byok", "provider": "openai"},
            },
        ).status_code
        == 502
    )
    result = client.post("/api/chat", json={"query": "外星文明宇宙歌剧火星殖民"}).json()
    assert result["rewrite_count"] == 2 and not result["citations"]


def test_byok_request_does_not_persist_credentials(client, tmp_path, monkeypatch):
    token = "private-byok-test-fixture-0123456789"
    original = httpx.Client
    requests = []

    def handler(req):
        requests.append(req)
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"hello from fixture"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: original(transport=httpx.MockTransport(handler), **kw),
    )
    result = client.post(
        "/api/chat",
        json={
            "query": "你好",
            "model_config_request": {
                "mode": "byok",
                "provider": "deepseek",
                "model": "test-model",
                "api_key": token,
            },
        },
    )
    result.raise_for_status()
    assert result.json()["answer"] == "hello from fixture"
    assert result.json()["llm_mode"] == "openai"
    assert str(requests[0].url) == "https://api.deepseek.com/v1/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {token}"
    assert json.loads(requests[0].content)["model"] == "test-model"
    for db in tmp_path.glob("*.sqlite3*"):
        assert token.encode() not in db.read_bytes()
    assert token not in client.get("/api/threads/" + result.json()["thread_id"]).text
