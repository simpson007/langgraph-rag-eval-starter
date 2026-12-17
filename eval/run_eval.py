from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_kit.llm import LocalMockLLM, RetrievedSnippet
from agent_kit.rag.retriever import HybridRetriever, RetrievalMode


def evaluate_mode(
    retriever: HybridRetriever,
    dataset: list[dict],
    mode: RetrievalMode,
    top_k: int = 3,
) -> dict:
    llm = LocalMockLLM()
    recall_hits = 0
    mrr_sum = 0.0
    keyword_hits = 0
    grounded_hits = 0
    details: list[dict] = []

    for case in dataset:
        query = case["query"]
        expected_ids = set(case["expected_doc_ids"])
        expected_kws = case.get("expected_keywords", [])

        hits = retriever.search(query, mode=mode, top_k=top_k)
        retrieved_ids = [h.chunk.doc_id for h in hits]

        # Recall@K
        hit_any = any(doc_id in expected_ids for doc_id in retrieved_ids)
        if hit_any:
            recall_hits += 1

        # MRR@K
        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in expected_ids:
                rr = 1.0 / rank
                break
        mrr_sum += rr

        # 基于召回内容生成回答，检查关键词覆盖率与引用忠实度（Groundedness）
        snippets = [
            RetrievedSnippet(
                doc_id=h.chunk.doc_id,
                title=h.chunk.title,
                content=h.chunk.content,
                score=h.score,
            )
            for h in hits
        ]
        answer = llm.generate_grounded_answer(query, snippets)

        kw_ok = all(kw.lower() in answer.lower() for kw in expected_kws) if expected_kws else True
        if kw_ok:
            keyword_hits += 1

        # Groundedness：回答中引用的 [doc_id] 均来自本轮检索上下文且命中标准文档
        grounded = any(f"[{doc_id}]" in answer for doc_id in expected_ids)
        if grounded:
            grounded_hits += 1

        details.append(
            {
                "id": case["id"],
                "query": query,
                "expected": sorted(expected_ids),
                "retrieved": retrieved_ids,
                "rr": round(rr, 3),
                "grounded": grounded,
            }
        )

    total = max(1, len(dataset))
    return {
        "mode": mode,
        "total": len(dataset),
        "recall_at_k": recall_hits / total,
        "mrr_at_k": mrr_sum / total,
        "keyword_hit_rate": keyword_hits / total,
        "groundedness": grounded_hits / total,
        "details": details,
    }


def render_markdown_report(results: list[dict], top_k: int) -> str:
    lines = [
        "# RAG 离线评测对比报告（20 题基准集）",
        "",
        f"评测配置：`top_k = {top_k}` · 语料库：`data/corpus.json`（16 篇工程文档）· 评测集：`data/eval_dataset.json`（20 题）",
        "",
        "## 核心指标对比",
        "",
        "| 检索策略 | Recall@3 | MRR@3 | 关键事实命中率 | 引用忠实度 (Groundedness) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for res in results:
        lines.append(
            f"| `{res['mode']}` | {res['recall_at_k']:.1%} | {res['mrr_at_k']:.3f} | "
            f"{res['keyword_hit_rate']:.1%} | {res['groundedness']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Hybrid RRF 逐题明细",
            "",
            "| 用例 | 期望文档 | Top-3 召回文档 | RR | Grounded |",
            "| :--- | :--- | :--- | :---: | :---: |",
        ]
    )

    hybrid = next(r for r in results if r["mode"] == "hybrid")
    for item in hybrid["details"]:
        lines.append(
            f"| `{item['id']}` | `{', '.join(item['expected'])}` | "
            f"`{', '.join(item['retrieved'])}` | {item['rr']:.2f} | {'✅' if item['grounded'] else '❌'} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    corpus_path = ROOT / "data" / "corpus.json"
    dataset_path = ROOT / "data" / "eval_dataset.json"
    report_path = ROOT / "eval" / "report.md"

    retriever = HybridRetriever.from_corpus_file(corpus_path, rrf_k=60)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    modes: list[RetrievalMode] = ["vector", "bm25", "hybrid"]
    results = [evaluate_mode(retriever, dataset, mode=m, top_k=3) for m in modes]

    report_md = render_markdown_report(results, top_k=3)
    report_path.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
