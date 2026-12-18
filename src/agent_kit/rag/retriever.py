from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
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
    """用于轻量词法向量表示的字符 n-gram（无外部模型权重依赖）。"""
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: DocumentChunk
    score: float
    method: RetrievalMode
    bm25_score: float = 0.0
    vector_score: float = 0.0
    bm25_rank: int | None = None
    vector_rank: int | None = None

    def detail(self) -> dict:
        return {
            **asdict(self.chunk),
            "score": self.score,
            "method": self.method,
            "bm25_score": self.bm25_score,
            "vector_score": self.vector_score,
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
        }


class HybridRetriever:
    """
    支持 BM25 词法检索、轻量字符 TF-IDF 稀疏向量余弦检索、以及 Reciprocal Rank Fusion (RRF) 混合检索。
    """

    def __init__(self, chunks: list[DocumentChunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k

        # BM25 索引
        self._bm25_tokens = [tokenize(f"{c.title} {c.content}") for c in chunks]
        self._doc_lens = [len(t) for t in self._bm25_tokens]
        self._avg_dl = (
            (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        )
        self._bm25_tfs = [Counter(t) for t in self._bm25_tokens]
        self._bm25_df: Counter[str] = Counter()
        for tf in self._bm25_tfs:
            for term in tf:
                self._bm25_df[term] += 1

        # 轻量字符 n-gram TF-IDF 向量索引（不等同于神经网络语义嵌入）
        self._vec_grams = [char_ngrams(f"{c.title} {c.content}", n=2) for c in chunks]
        self._vec_df: Counter[str] = Counter()
        for grams in self._vec_grams:
            for g in set(grams):
                self._vec_df[g] += 1
        self._doc_vectors = [self._to_tfidf_vector(g) for g in self._vec_grams]

    @classmethod
    def from_corpus_file(cls, path: Path, rrf_k: int = 60) -> HybridRetriever:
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

    def search_bm25(
        self, query: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75
    ) -> list[ScoredChunk]:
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
                scored.append(
                    ScoredChunk(
                        chunk=self.chunks[idx],
                        score=score,
                        method="bm25",
                        bm25_score=score,
                    )
                )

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
                scored.append(
                    ScoredChunk(
                        chunk=self.chunks[idx],
                        score=sim,
                        method="vector",
                        vector_score=sim,
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def compare(
        self, query: str, top_k: int = 3, candidate_k: int = 12
    ) -> dict[str, list[ScoredChunk]]:
        limit = max(top_k, candidate_k)
        bm = self.search_bm25(query, top_k=limit)
        vec = self.search_vector(query, top_k=limit)
        b = {h.chunk.chunk_id: (i, h) for i, h in enumerate(bm, 1)}
        v = {h.chunk.chunk_id: (i, h) for i, h in enumerate(vec, 1)}

        def enrich(cid, method):
            br, bh = b.get(cid, (None, None))
            vr, vh = v.get(cid, (None, None))
            rrf = (1 / (self.rrf_k + br) if br else 0) + (
                1 / (self.rrf_k + vr) if vr else 0
            )
            bs = bh.score if bh else 0.0
            vs = vh.score if vh else 0.0
            return ScoredChunk(
                (bh or vh).chunk,
                {"hybrid": rrf, "bm25": bs, "vector": vs}[method],
                method,
                bs,
                vs,
                br,
                vr,
            )

        hybrid = sorted(
            (enrich(cid, "hybrid") for cid in set(b) | set(v)),
            key=lambda h: (-h.score, h.chunk.chunk_id),
        )
        return {
            "bm25": [enrich(h.chunk.chunk_id, "bm25") for h in bm[:top_k]],
            "vector": [enrich(h.chunk.chunk_id, "vector") for h in vec[:top_k]],
            "hybrid": hybrid[:top_k],
        }

    def search_hybrid_rrf(
        self, query: str, top_k: int = 5, candidate_k: int = 12
    ) -> list[ScoredChunk]:
        return self.compare(query, top_k, candidate_k)["hybrid"]

    def search(
        self, query: str, mode: RetrievalMode = "hybrid", top_k: int = 3
    ) -> list[ScoredChunk]:
        return self.compare(query, top_k)[mode]
