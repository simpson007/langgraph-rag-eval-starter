from __future__ import annotations

import json
from pathlib import Path
import uuid
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent_kit.config import settings
from agent_kit.graph.workflow import AgentWorkflow
from agent_kit.llm import create_llm_provider
from agent_kit.rag.retriever import HybridRetriever


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题或操作指令")
    thread_id: str | None = Field(default=None, description="会话线程 ID，用于 Checkpointer 持久化")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    approved: bool
    reviewer: str = Field(default="operator")
    note: str = Field(default="")


def create_app(workflow: AgentWorkflow | None = None) -> FastAPI:
    app = FastAPI(
        title="langgraph-rag-eval-starter",
        version="0.1.0",
        description="Stateful LangGraph Agent with Hybrid RRF RAG, Self-RAG rewrite guard, HITL interrupt/resume, and SSE streaming.",
    )

    active_workflow = workflow or AgentWorkflow(
        retriever=HybridRetriever.from_corpus_file(settings.resolved_corpus_path),
        llm=create_llm_provider(settings),
    )
    app.state.workflow = active_workflow

    ui_html_path = Path(__file__).with_name("ui.html")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def workbench() -> HTMLResponse:
        return HTMLResponse(ui_html_path.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "llm_mode": settings.llm_mode}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        tid = req.thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        return active_workflow.invoke(query=req.query, thread_id=tid)

    @app.post("/api/chat/resume")
    def resume(req: ResumeRequest) -> dict:
        return active_workflow.resume(
            thread_id=req.thread_id,
            approved=req.approved,
            reviewer=req.reviewer,
            note=req.note,
        )

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        tid = req.thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        result = active_workflow.invoke(query=req.query, thread_id=tid)

        async def event_generator() -> AsyncIterator[str]:
            # 先下发状态机执行轨迹元事件
            meta = {
                "thread_id": tid,
                "status": result["status"],
                "route": result.get("route"),
                "trace": result.get("trace", []),
                "citations": result.get("citations", []),
            }
            yield f"event: meta\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n"

            if result["status"] == "interrupted":
                yield f"event: interrupt\ndata: {json.dumps(result['interrupt'], ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            # 按 OpenAI 兼容 SSE delta 协议增量流式吐出回答
            answer = result["answer"]
            chunk_size = 18
            for i in range(0, len(answer), chunk_size):
                piece = answer[i : i + chunk_size]
                payload = {"choices": [{"delta": {"content": piece}}]}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Thread-Id": tid},
        )

    return app


app = create_app()
