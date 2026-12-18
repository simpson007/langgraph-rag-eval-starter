from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agent_kit.evaluation import evaluate
from agent_kit.rag.retriever import HybridRetriever


def render(report):
    k = report["top_k"]
    lines = [
        "# RAG 可复现离线评测",
        "",
        f"内置语料 · {report['total']} 道检索题 · Top-{k} · 确定性内容预览（非真实 LLM）",
        "",
        f"路由准确率：{report['route_accuracy']:.1%}（{len(report['route_details'])} 条，含独立路由探针）",
        "",
        f"| 策略 | Recall@{k} | MRR@{k} | Hit@{k} | 关键词覆盖 | 标准引用命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['mode']} | {r['recall_at_k']:.1%} | {r['mrr_at_k']:.3f} | {r['hit_at_k']:.1%} | {r['keyword_hit_rate']:.1%} | {r['citation_hit_rate']:.1%} |"
        )
    lines += [
        "",
        "Recall 按标准相关文档集合计算；排名按 chunk。引用命中和关键词覆盖不代表语义忠实度。此小型自建题库不代表生产效果。",
        "",
        "## Hybrid 逐题",
        "",
        "| 用例 | 标准文档 | 召回文档 | Recall | RR | 缺失关键词 |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in report["results"][-1]["details"]:
        lines.append(
            f"| {r['id']} | {', '.join(r['expected'])} | {', '.join(r['retrieved'])} | {r['recall']:.2f} | {r['rr']:.2f} | {', '.join(r['missing_keywords']) or '—'} |"
        )
    lines += [
        "",
        "## 多文档挑战集（单独统计，不与 20 题基线混算）",
        "",
        "| 策略 | Recall | MRR | 关键词覆盖 |",
        "|---|---:|---:|---:|",
    ]
    for r in report["challenge_results"]:
        lines.append(
            f"| {r['mode']} | {r['recall_at_k']:.1%} | {r['mrr_at_k']:.3f} | {r['keyword_hit_rate']:.1%} |"
        )
    lines += ["", "### 路由失败样例", ""]
    for r in report["route_details"]:
        if not r["correct"]:
            lines.append(
                f"- {r['query']}：期望 `{r['expected']}`，实际 `{r['actual']}`。"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = evaluate(
        HybridRetriever.from_corpus_file(ROOT / "data/corpus.json"),
        json.loads((ROOT / "data/eval_dataset.json").read_text()),
        3,
    )
    text = render(report)
    (ROOT / "eval/report.md").write_text(text, encoding="utf-8")
    print(text)
