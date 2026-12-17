from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agent_kit.rag.chunker import DocumentChunk, chunk_document

RetrievalMode = Literal["bm25", "vector", "hybrid"]

_WORD_RE = re.compile(r"[a-zA-Z0-9_./:-]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """
    中英混合分词：
    - 英文/数字/技术标识符保留完整词元（如 ERR_CONNECTION_RESET、TextDecoder、k=60）；
    - 中文连续片段按字与 2-gram 切分，兼顾单字与双字词召回。
    """
    lowered = text.lower()
    tokens: list[str] = []

    for match in _WORD_RE.findall(lowered):
        tokens.append(match)
        # 对带下划线/连字符的复合词额外拆出子词元
        if "_" in match or "-" in match:
            for part in re.split(r"[_-]+", match):
                if len(part) >= 2:
                    tokens.append(part)

    for seg in _CJK_RE.findall(lowered):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(list(seg))
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))

    return tokens


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """用于轻量局部语义向量表示的字符 n-gram（无外部模型权重依赖）。"""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: DocumentChunk
    score: float
    method: RetrievalMode


class HybridRetriever:
    """
    支持 BM25 词法检索、轻量稀疏语义向量余弦检索、以及 Reciprocal Rank Fusion (RRF) 混合检索。
    """

    def __init__(self, chunks: list[DocumentChunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k

        # BM25 索引
        self._bm25_tokens = [tokenize(f"{c.title} {c.content}") for c in chunks]
        self._doc_lens = [len(t) for t in self._bm25_tokens]
        self._avg_dl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        self._bm25_tfs = [Counter(t) for t in self._bm25_tokens]
        self._bm25_df: Counter[str] = Counter()
        for tf in self._bm25_tfs:
            for term in tf:
                self._bm25_df[term] += 1

        # 轻量字符 n-gram TF-IDF 向量索引（模拟语义相似度通道）
        self._vec_grams = [char_ngrams(f"{c.title} {c.content}", n=2) for c in chunks]
        self._vec_df: Counter[str] = Counter()
        for grams in self._vec_grams:
            for g in set(grams):
                self._vec_df[g] += 1
        self._doc_vectors = [self._to_tfidf_vector(g) for g in self._vec_grams]

    @classmethod
    def from_corpus_file(cls, path: Path, rrf_k: int = 60) -> "HybridRetriever":
        raw_docs = json.loads(path.read_text(encoding="utf-8"))
        chunks: list[DocumentChunk] = []
        for doc in raw_docs:
            chunks.extend(
                chunk_document(
                    doc_id=doc["id"],
                    title=doc["title"],
                    category=doc.get("category", "general"),
                    content=doc["content"],
                )
            )
        return cls(chunks=chunks, rrf_k=rrf_k)

    def _to_tfidf_vector(self, grams: list[str]) -> dict[str, float]:
        if not grams:
            return {}
        n_docs = max(1, len(self.chunks))
        tf = Counter(grams)
        vec: dict[str, float] = {}
        for g, count in tf.items():
            idf = math.log((n_docs + 1) / (self._vec_df.get(g, 0) + 1)) + 1.0
            vec[g] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def search_bm25(self, query: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[ScoredChunk]:
        q_tokens = tokenize(query)
        n_docs = len(self.chunks)
        if not q_tokens or n_docs == 0:
            return []

        scored: list[ScoredChunk] = []
        for idx, tf in enumerate(self._bm25_tfs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._bm25_df[term]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * (freq * (k1 + 1.0)) / denom
            if score > 0:
                scored.append(ScoredChunk(chunk=self.chunks[idx], score=score, method="bm25"))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def search_vector(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        q_vec = self._to_tfidf_vector(char_ngrams(query, n=2))
        if not q_vec:
            return []

        scored: list[ScoredChunk] = []
        for idx, d_vec in enumerate(self._doc_vectors):
            sim = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            if sim > 0:
                scored.append(ScoredChunk(chunk=self.chunks[idx], score=sim, method="vector"))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def search_hybrid_rrf(self, query: str, top_k: int = 5, candidate_k: int = 12) -> list[ScoredChunk]:
        bm25_hits = self.search_bm25(query, top_k=candidate_k)
        vec_hits = self.search_vector(query, top_k=candidate_k)

        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, DocumentChunk] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit.chunk.chunk_id
            chunk_by_id[cid] = hit.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, hit in enumerate(vec_hits, start=1):
            cid = hit.chunk.chunk_id
            chunk_by_id[cid] = hit.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        merged = [
            ScoredChunk(chunk=chunk_by_id[cid], score=score, method="hybrid")
            for cid, score in rrf_scores.items()
        ]
        merged.sort(key=lambda item: item.score, reverse=True)
        return merged[:top_k]

    def search(self, query: str, mode: RetrievalMode = "hybrid", top_k: int = 3) -> list[ScoredChunk]:
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k)
        if mode == "vector":
            return self.search_vector(query, top_k=top_k)
        return self.search_hybrid_rrf(query, top_k=top_k)
