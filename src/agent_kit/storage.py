"""Workspace-scoped demo storage. Checkpoint state is stored separately by LangGraph."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from pypdf import PdfReader

from agent_kit.rag.chunker import DocumentChunk, chunk_document

MAX_BYTES = 5 * 1024 * 1024
MAX_CHARS = 200_000
MAX_DOCS = 20
MAX_TOTAL_CHARS = 500_000


class StorageConflict(ValueError):
    pass


class WorkspaceStore:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "workspaces.sqlite3"
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS threads(workspace TEXT, id TEXT, title TEXT, updated REAL, PRIMARY KEY(workspace,id));
                CREATE TABLE IF NOT EXISTS documents(workspace TEXT, id TEXT, name TEXT, size INTEGER, chars INTEGER, chunks TEXT, created REAL, PRIMARY KEY(workspace,id));
            """)

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    def create_thread(self, owner, tid=None, title="新会话"):
        tid = tid or uuid.uuid4().hex
        with self.db() as db:
            db.execute(
                "INSERT OR IGNORE INTO threads VALUES (?,?,?,?)",
                (owner, tid, title, time.time()),
            )
        return tid

    def thread(self, owner, tid):
        with self.db() as db:
            row = db.execute(
                "SELECT id,title,updated FROM threads WHERE workspace=? AND id=?",
                (owner, tid),
            ).fetchone()
        return dict(row) if row else None

    def threads(self, owner):
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT id,title,updated FROM threads WHERE workspace=? ORDER BY updated DESC LIMIT 100",
                    (owner,),
                )
            ]

    def touch(self, owner, tid, query=""):
        with self.db() as db:
            db.execute(
                "UPDATE threads SET updated=?,title=CASE WHEN title=? AND ?<>? THEN ? ELSE title END WHERE workspace=? AND id=?",
                (time.time(), "新会话", query, "", query[:40], owner, tid),
            )

    def upload(self, owner, name, raw):
        name = Path(name.replace("\\", "/")).name[:200]
        if len(raw) > MAX_BYTES:
            raise StorageConflict("文件不能超过 5 MB。")
        ext = Path(name).suffix.lower()
        if ext not in (".md", ".txt", ".pdf"):
            raise StorageConflict("仅支持 Markdown、TXT 和含文字层的 PDF 文件。")
        doc_id = "upload_" + hashlib.sha256(raw).hexdigest()[:24]
        with self.db() as db:
            existing = db.execute(
                "SELECT id FROM documents WHERE workspace=? AND id=?", (owner, doc_id)
            ).fetchone()
            if existing:
                return {"id": doc_id, "duplicate": True}
        if ext == ".pdf":
            try:
                reader = PdfReader(io.BytesIO(raw))
                if reader.is_encrypted or len(reader.pages) > 100:
                    raise StorageConflict("PDF 不能加密且最多 100 页。")
                segments = [
                    (i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)
                ]
            except StorageConflict:
                raise
            except Exception:  # noqa: BLE001 - third-party parser boundary
                raise StorageConflict("PDF 解析失败。请检查文件格式。") from None
        else:
            try:
                segments = [(None, raw.decode("utf-8-sig"))]
            except UnicodeError:
                raise StorageConflict("文本文件需要 UTF-8 编码。") from None
        chars = sum(len(t) for _, t in segments)
        if chars > MAX_CHARS:
            raise StorageConflict("文档文字超过 20 万字符限制。")
        chunks = []
        for page, text in segments:
            chunks.extend(
                chunk_document(
                    doc_id,
                    name,
                    "upload",
                    text,
                    600,
                    80,
                    source=name,
                    page=page,
                    index_offset=len(chunks),
                    respect_boundaries=True,
                )
            )
        if not chunks:
            raise StorageConflict("没有可索引的文本；扫描件暂不支持 OCR。")
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            count, total = db.execute(
                "SELECT COUNT(*),COALESCE(SUM(chars),0) FROM documents WHERE workspace=?",
                (owner,),
            ).fetchone()
            if count >= MAX_DOCS or total + chars > MAX_TOTAL_CHARS:
                raise StorageConflict("知识库空间已满（20 份上传 / 50 万字符）。")
            db.execute(
                "INSERT OR IGNORE INTO documents VALUES (?,?,?,?,?,?,?)",
                (
                    owner,
                    doc_id,
                    name,
                    len(raw),
                    chars,
                    json.dumps([asdict(c) for c in chunks], ensure_ascii=False),
                    time.time(),
                ),
            )
        return {"id": doc_id, "name": name, "chunks": len(chunks), "duplicate": False}

    def documents(self, owner):
        with self.db() as db:
            rows = list(
                db.execute(
                    "SELECT id,name,size,chars,chunks,created FROM documents WHERE workspace=? ORDER BY created DESC",
                    (owner,),
                )
            )
        return [
            {**dict(r), "chunks": len(json.loads(r["chunks"])), "source": "upload"}
            for r in rows
        ]

    def chunks(self, owner, doc_id=None):
        with self.db() as db:
            query = "SELECT chunks FROM documents WHERE workspace=?"
            params = [owner]
            if doc_id is not None:
                query += " AND id=?"
                params.append(doc_id)
            rows = list(db.execute(query + " ORDER BY id", params))
        return [DocumentChunk(**c) for r in rows for c in json.loads(r["chunks"])]

    def delete(self, owner, doc_id):
        with self.db() as db:
            return (
                db.execute(
                    "DELETE FROM documents WHERE workspace=? AND id=?", (owner, doc_id)
                ).rowcount
                > 0
            )
