from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field, SecretStr

from agent_kit.config import settings
from agent_kit.evaluation import evaluate
from agent_kit.graph.workflow import AgentWorkflow, WorkflowConflict
from agent_kit.llm import (
    PROVIDERS,
    LocalMockLLM,
    ModelError,
    OpenAICompatibleLLM,
    RunCancelled,
    create_llm_provider,
)
from agent_kit.rag.retriever import HybridRetriever, RetrievalMode
from agent_kit.storage import MAX_BYTES, StorageConflict, WorkspaceStore


class ModelConfig(BaseModel):
    mode: Literal["mock", "server", "byok"] = "server"
    provider: Literal["openai", "deepseek", "dashscope"] = "openai"
    model: str = Field(default="", max_length=120)
    api_key: SecretStr | None = None


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,80}$")
    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=3, ge=1, le=10)
    model_config_request: ModelConfig = Field(default_factory=ModelConfig)


class ResumeRequest(BaseModel):
    thread_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    approved: bool
    reviewer: str = Field(default="operator", max_length=80)
    note: str = Field(default="", max_length=500)
    approval_id: str | None = Field(default=None, max_length=80)


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class EvalRequest(BaseModel):
    top_k: int = Field(default=3, ge=1, le=10)


def create_app(
    workflow: AgentWorkflow | None = None, *, runtime_dir: Path | None = None
) -> FastAPI:
    app = FastAPI(title="Agent Workbench", version="0.2.0")
    directory = Path(runtime_dir or settings.resolved_runtime_dir)
    store = WorkspaceStore(directory)
    checkpointer = SqliteSaver(
        sqlite3.connect(
            directory / "checkpoints.sqlite3", check_same_thread=False, timeout=10
        )
    )
    checkpointer.setup()
    baseline = HybridRetriever.from_corpus_file(settings.resolved_corpus_path)
    dataset = json.loads(
        settings.resolved_eval_dataset_path.read_text(encoding="utf-8")
    )
    locks = [threading.Lock() for _ in range(128)]
    app.state.store = store
    app.state.checkpointer = checkpointer
    cookie = "agent_workspace"
    ui = Path(__file__).parent

    def owner(request):
        return request.state.workspace

    def internal(request, tid):
        return f"{owner(request)}:{tid}"

    def lock_for(request, tid):
        return locks[hash(internal(request, tid)) % len(locks)]

    def lookup(request, tid):
        if not store.thread(owner(request), tid):
            raise HTTPException(404, "会话不存在。")

    def retriever(request):
        chunks = store.chunks(owner(request))
        return HybridRetriever(baseline.chunks + chunks) if chunks else baseline

    def make_llm(config, cancel=None):
        if config.mode == "mock":
            return LocalMockLLM()
        if config.mode == "byok":
            if not settings.allow_byok:
                raise ModelError("此服务未开启 BYOK。")
            key = config.api_key.get_secret_value().strip() if config.api_key else ""
            if not key or len(key) > 512:
                raise ModelError("请输入有效的 API Key。")
            _, base, defaults = PROVIDERS[config.provider]
            cfg = settings.model_copy(
                update={
                    "llm_mode": "openai",
                    "openai_api_key": key,
                    "openai_base_url": base,
                    "openai_model": config.model.strip() or defaults[0],
                }
            )
            return OpenAICompatibleLLM(cfg, cancel=cancel)
        return create_llm_provider(settings, cancel=cancel)

    def make_workflow(request, model=None, cancel=None):
        return workflow or AgentWorkflow(
            retriever(request),
            make_llm(model or ModelConfig(mode="mock"), cancel),
            checkpointer=checkpointer,
            cancel=cancel,
        )

    def tid_for(request, req):
        return store.create_thread(owner(request), req.thread_id)

    def wire(result, tid):
        return {**result, "thread_id": tid}

    def acquire(request, tid):
        lock = lock_for(request, tid)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "会话正在执行，请稍后重试。")
        return lock

    def public_error(e):
        if isinstance(e, WorkflowConflict):
            return 409, str(e)
        if isinstance(e, ModelError):
            return 502, str(e)
        if isinstance(e, RunCancelled):
            return 409, "请求已取消。"
        logging.getLogger(__name__).error("Agent run failed: %s", type(e).__name__)
        return 500, "执行失败，请重试。"

    @app.middleware("http")
    async def workspace(request: Request, call_next):
        token = request.cookies.get(cookie, "")
        is_new = not re.fullmatch(r"[a-f0-9]{64}", token)
        request.state.workspace = secrets.token_hex(32) if is_new else token
        # Reject explicitly cross-site browser writes; non-browser local curl works.
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "跨站请求已拒绝。"}, 403)
        if request.url.path == "/api/knowledge/upload":
            length = request.headers.get("content-length", "")
            if length.isdecimal() and int(length) > MAX_BYTES + 65536:
                from fastapi.responses import JSONResponse

                return JSONResponse({"detail": "文件不能超过 5 MB。"}, 413)
        response = await call_next(request)
        if is_new:
            is_https = (
                request.url.scheme == "https"
                or request.headers.get("x-forwarded-proto") == "https"
            )
            response.set_cookie(
                cookie,
                request.state.workspace,
                httponly=True,
                samesite="strict",
                secure=is_https,
                max_age=30 * 86400,
            )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    def workbench():
        return FileResponse(ui / "ui.html", media_type="text/html")

    @app.get("/assets/{name}", include_in_schema=False)
    def asset(name: str):
        if name not in ("ui.js", "ui.css"):
            raise HTTPException(404)
        return FileResponse(ui / name)

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "llm_mode": settings.llm_mode,
            "version": "0.2.0",
            "workspace": "cookie-scoped",
            "checkpoint": "sqlite",
        }

    @app.get("/api/bootstrap")
    def bootstrap(request: Request):
        return {
            "threads": store.threads(owner(request)),
            "server_mode": settings.llm_mode,
            "server_configured": bool(settings.openai_api_key),
            "server_model": settings.openai_model
            if settings.llm_mode == "openai"
            else "deterministic-local",
            "allow_byok": settings.allow_byok,
            "providers": [
                {"id": k, "label": v[0], "models": v[2]} for k, v in PROVIDERS.items()
            ],
        }

    @app.post("/api/threads", status_code=201)
    def create_thread(request: Request):
        tid = store.create_thread(owner(request))
        return store.thread(owner(request), tid)

    @app.get("/api/threads")
    def threads(request: Request):
        return store.threads(owner(request))

    @app.get("/api/threads/{tid}")
    def thread(request: Request, tid: str):
        lookup(request, tid)
        w = make_workflow(request)
        snap = w.snapshot(internal(request, tid))
        if not snap.get("query"):
            snap["status"] = "idle"
        return {
            **wire(w._format_output(snap, tid), tid),
            "messages": snap.get("messages", []),
            "query": snap.get("query", ""),
            "title": store.thread(owner(request), tid)["title"],
        }

    @app.post("/api/chat")
    def chat(request: Request, req: ChatRequest):
        tid = tid_for(request, req)
        lock = acquire(request, tid)
        try:
            result = make_workflow(request, req.model_config_request).invoke(
                req.query, internal(request, tid), req.retrieval_mode, req.top_k
            )
            store.touch(owner(request), tid, req.query)
            return wire(result, tid)
        except Exception as e:  # noqa: BLE001 - sanitize failures at the API boundary
            status, msg = public_error(e)
            raise HTTPException(status, msg) from None
        finally:
            lock.release()

    @app.post("/api/chat/resume")
    def resume(request: Request, req: ResumeRequest):
        tid = req.thread_id
        lookup(request, tid)
        lock = acquire(request, tid)
        try:
            result = make_workflow(request).resume(
                internal(request, tid),
                req.approved,
                req.reviewer,
                req.note,
                req.approval_id,
            )
            store.touch(owner(request), tid)
            return wire(result, tid)
        except Exception as e:  # noqa: BLE001 - sanitize failures at the API boundary
            status, msg = public_error(e)
            raise HTTPException(status, msg) from None
        finally:
            lock.release()

    @app.post("/api/chat/stream")
    async def chat_stream(request: Request, req: ChatRequest):
        tid = tid_for(request, req)
        lock = acquire(request, tid)
        cancel = threading.Event()
        events = queue.Queue(maxsize=64)

        def push(event):
            while not cancel.is_set():
                try:
                    events.put(event, timeout=0.1)
                    return
                except queue.Full:
                    pass

        def work():
            try:
                w = make_workflow(request, req.model_config_request, cancel)
                for event in w.stream(
                    req.query, internal(request, tid), req.retrieval_mode, req.top_k
                ):
                    if cancel.is_set():
                        break
                    if event["type"] == "meta":
                        event["thread_id"] = tid
                    if event["type"] == "result":
                        event["result"] = wire(event["result"], tid)
                        store.touch(owner(request), tid, req.query)
                    push(event)
            except Exception as e:  # noqa: BLE001 - sanitize failures at the API boundary
                status, msg = public_error(e)
                push({"type": "error", "status": status, "message": msg})
            finally:
                lock.release()
                push(None)

        threading.Thread(target=work, daemon=True).start()

        async def event_generator():
            last = time.monotonic()
            try:
                while True:
                    if await request.is_disconnected():
                        return
                    try:
                        event = events.get_nowait()
                    except queue.Empty:
                        if time.monotonic() - last > 10:
                            yield ": heartbeat\n\n"
                            last = time.monotonic()
                        await asyncio.sleep(0.015)
                        continue
                    if event is None:
                        yield "data: [DONE]\n\n"
                        return
                    kind = event.pop("type")
                    if kind == "delta":
                        payload = {
                            "choices": [{"delta": {"content": event["content"]}}]
                        }
                        prefix = ""
                    elif kind == "result":
                        payload = event["result"]
                        prefix = "event: result\n"
                    else:
                        payload = event
                        prefix = f"event: {kind}\n"
                    yield (
                        prefix
                        + "data: "
                        + json.dumps(payload, ensure_ascii=False)
                        + "\n\n"
                    )
                    last = time.monotonic()
            finally:
                cancel.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "X-Accel-Buffering": "no",
                "X-Thread-Id": tid,
                "Cache-Control": "no-cache, no-transform",
            },
        )

    @app.get("/api/knowledge")
    def knowledge(request: Request):
        docs = {}
        for c in baseline.chunks:
            d = docs.setdefault(
                c.doc_id,
                {
                    "id": c.doc_id,
                    "name": c.title,
                    "source": "built-in",
                    "chunks": 0,
                    "chars": 0,
                },
            )
            d["chunks"] += 1
            d["chars"] += len(c.content)
        return {
            "documents": list(docs.values()) + store.documents(owner(request)),
            "vector_type": "character bigram TF-IDF",
            "rrf_k": baseline.rrf_k,
        }

    @app.post("/api/knowledge/upload", status_code=201)
    def upload(request: Request, file: Annotated[UploadFile, File()]):
        try:
            return store.upload(
                owner(request), file.filename or "", file.file.read(MAX_BYTES + 1)
            )
        except StorageConflict as e:
            raise HTTPException(400, str(e)) from None
        finally:
            file.file.close()

    @app.get("/api/knowledge/{doc_id}/chunks")
    def chunks(request: Request, doc_id: str):
        data = [c for c in baseline.chunks if c.doc_id == doc_id] or store.chunks(
            owner(request), doc_id
        )
        if not data:
            raise HTTPException(404, "文档不存在。")
        return {"chunks": [asdict(c) for c in data]}

    @app.delete("/api/knowledge/{doc_id}")
    def delete(request: Request, doc_id: str):
        if not store.delete(owner(request), doc_id):
            raise HTTPException(404, "可删除的上传文档不存在。")
        return {"deleted": doc_id}

    @app.post("/api/retrieval/compare")
    def compare(request: Request, req: CompareRequest):
        r = retriever(request)
        start = time.perf_counter()
        results = r.compare(req.query, req.top_k)
        return {
            "results": {m: [h.detail() for h in hits] for m, hits in results.items()},
            "top_k": req.top_k,
            "chunk_count": len(r.chunks),
            "rrf_k": r.rrf_k,
            "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
        }

    @app.post("/api/eval/run")
    def run_eval(req: EvalRequest):
        return evaluate(baseline, dataset, req.top_k)

    return app


app = create_app()
