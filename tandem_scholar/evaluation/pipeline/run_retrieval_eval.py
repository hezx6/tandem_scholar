"""
run_retrieval_eval.py — 检索侧评估（Recall@K / MRR / Precision@K）。

对 模式 × 题目 全矩阵跑检索，聚合指标并输出：
  - reports/retrieval_results.jsonl  每题×模式原始指标
  - reports/retrieval_report.md      Markdown 对比表 + LaTeX 表 + 失败案例分析

用法：
  uv run python -m tandem_scholar.evaluation.pipeline.run_retrieval_eval
  # 自定义
  uv run python -m tandem_scholar.evaluation.pipeline.run_retrieval_eval \
      --modes vector bm25 hybrid(0.5) --k-values 3 5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from .._compat import apply_ragas_compat

apply_ragas_compat()  # noqa: E402

from ..backends.retrievers import RetrievalBackend  # noqa: E402
from ..config import (  # noqa: E402
    QUESTIONS_FILE,
    REPORTS_DIR,
    RETRIEVAL_K_VALUES,
    RETRIEVAL_MODES,
    RETRIEVAL_RESULTS_FILE,
)
from ..dataset.review_dataset import _load  # noqa: E402
from ..metrics.retrieval_metrics import evaluate_retrieval  # noqa: E402


def _agg(records: list[dict], mode: str, key: str, prefix: str = "metrics") -> float:
    vals = [r[prefix][key] for r in records if r["mode"] == mode and key in r[prefix]]
    return statistics.mean(vals) if vals else 0.0


def _fmt_table(records: list[dict], modes: list[str], difficulties: list[str] | None, keys: list[str], prefix: str = "metrics") -> str:
    """生成 Markdown 表。"""
    rows = []
    header = "| Mode | " + " | ".join(f"**{k}**" for k in keys) + " |"
    sep = "|" + "---|" * (len(keys) + 1)
    rows.append(header)
    rows.append(sep)
    for mode in modes:
        subset = records if difficulties is None else [r for r in records if r["difficulty"] in difficulties]
        vals = " | ".join(f"{_agg(subset, mode, k, prefix):.3f}" for k in keys)
        rows.append(f"| {mode} | {vals} |")
    return "\n".join(rows)


def _fmt_latex(records: list[dict], modes: list[str], difficulties: list[str] | None, keys: list[str], prefix: str = "metrics", label: str = "retrieval") -> str:
    """生成 LaTeX tabular 片段（可直接粘贴进 manuscript.tex）。"""
    lines = ["\\begin{table}[ht]", "\\centering", "\\small", "\\begin{tabular}{l" + "c" * len(keys) + "}", "\\toprule"]
    lines.append("Mode & " + " & ".join(keys) + " \\\\")
    lines.append("\\midrule")
    for mode in modes:
        subset = records if difficulties is None else [r for r in records if r["difficulty"] in difficulties]
        vals = " & ".join(f"{_agg(subset, mode, k, prefix):.3f}" for k in keys)
        lines.append(f"{mode} & {vals} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(f"\\caption{{Retrieval metrics, {prefix.replace('_', '-')} level (difficulties: {difficulties or 'all'}).}}")
    lines.append(f"\\label{{tab:{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval-side evaluation (Recall@K / MRR).")
    parser.add_argument("--questions", type=str, default=str(QUESTIONS_FILE))
    parser.add_argument("--modes", nargs="+", default=list(RETRIEVAL_MODES.keys()))
    parser.add_argument("--k-values", type=int, nargs="+", default=RETRIEVAL_K_VALUES)
    args = parser.parse_args()

    qfile = Path(args.questions)
    questions = [q for q in _load(qfile) if q.get("reviewed", True)]
    if not questions:
        print(f"No reviewed questions in {qfile}. Run review_dataset --approve-all first.")
        return 1

    modes = [m for m in args.modes if m in RETRIEVAL_MODES]
    k_values = sorted(args.k_values)
    top_k = max(k_values)

    print(f"Questions: {len(questions)} | Modes: {modes} | K: {k_values}")
    backend = RetrievalBackend()
    backend.connect()

    results: list[dict] = []
    try:
        for mode in modes:
            hit_topk = 0
            for i, q in enumerate(questions, 1):
                try:
                    retrieved = backend.retrieve(q["question"], mode, top_k=top_k)
                except Exception as exc:  # noqa: BLE001
                    print(f"  !! [{mode}] q{i} failed: {str(exc)[:100]}", flush=True)
                    continue
                ids = [c["chunk_id"] for c in retrieved]
                relevant = set(q["golden_chunk_ids"])
                metrics = evaluate_retrieval(ids, relevant, k_values)
                # paper-level：按检索顺序去重 paper_id，与 golden_paper_ids 求重叠
                seen: set[str] = set()
                paper_ids_ordered = [p for p in (c["paper_id"] for c in retrieved) if not (p in seen or seen.add(p))]
                paper_metrics = evaluate_retrieval(paper_ids_ordered, set(q["golden_paper_ids"]), k_values)
                if metrics[f"recall@{min(k_values)}"] > 0:
                    hit_topk += 1
                results.append(
                    {
                        "qid": q.get("id", f"q{i}"),
                        "question": q["question"],
                        "difficulty": q["difficulty"],
                        "golden_paper_ids": sorted(q["golden_paper_ids"]),
                        "mode": mode,
                        "retrieved_ids": ids,
                        "relevant_ids": sorted(relevant),
                        "metrics": metrics,
                        "paper_metrics": paper_metrics,
                        "retrieved_papers": sorted({c["paper_id"] for c in retrieved}),
                        "retrieved_papers_ordered": paper_ids_ordered,
                    }
                )
            print(f"  [{mode}] done ({len(questions)} qs, top{min(k_values)}-hit {hit_topk}/{len(questions)})", flush=True)
    finally:
        backend.close()

    # 写原始结果
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with RETRIEVAL_RESULTS_FILE.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── 报告 ──
    keys = ["mrr"] + [f"recall@{k}" for k in k_values] + [f"precision@{k}" for k in k_values]
    md = ["# Retrieval-Side Evaluation Report", ""]
    md.append(f"Dataset: `{qfile.name}` — {len(questions)} questions | modes: {', '.join(modes)} | K: {k_values}")
    md.append("")
    md.append(
        "> Two granularities: **chunk-level** (golden_chunk_ids vs retrieved chunks) and "
        "**paper-level** (golden_paper_ids vs retrieved papers, dedup preserving order). "
        "Chunk-level is strict; paper-level reveals whether the right papers are found "
        "even when the exact chunk split differs (helps diagnose chunking effects)."
    )
    md.append("")

    for prefix, level_title in [("metrics", "Chunk-level"), ("paper_metrics", "Paper-level")]:
        md.append(f"## {level_title} — Overall (all difficulties)")
        md.append(_fmt_table(results, modes, None, keys, prefix))
        md.append("")
        for diff in ["easy", "medium", "hard"]:
            md.append(f"### {level_title} — {diff.capitalize()}")
            md.append(_fmt_table(results, modes, [diff], keys, prefix))
            md.append("")

    # 失败案例分析：hard 且 chunk-level recall@maxK == 0
    hard = [r for r in results if r["difficulty"] == "hard"]
    if hard:
        md.append("## Failure cases (hard questions with zero chunk-level recall)")
        failed_qids = {r["qid"] for r in hard if r["metrics"][f"recall@{max(k_values)}"] == 0}
        for qid in sorted(failed_qids):
            q_recs = [r for r in hard if r["qid"] == qid]
            md.append(f"### {qid} — {q_recs[0]['question'][:110]}")
            md.append(f"- golden papers: {', '.join(q_recs[0]['golden_paper_ids'])}")
            for r in q_recs:
                mk = f"recall@{max(k_values)}"
                md.append(f"  - **{r['mode']}**: chunk_recall={r['metrics'][mk]:.2f} | " f"paper_recall={r['paper_metrics'][mk]:.2f} | " f"top papers = {r['retrieved_papers'][:3]}")
        md.append("")

    # LaTeX 表
    md.append("## LaTeX tables (copy into manuscript.tex)")
    md.append("```latex")
    md.append("%% Chunk-level")
    md.append(_fmt_latex(results, modes, None, keys, "metrics", "retrieval_chunk"))
    md.append("%% Paper-level")
    md.append(_fmt_latex(results, modes, None, keys, "paper_metrics", "retrieval_paper"))
    md.append("```")
    md.append("")

    report_file = REPORTS_DIR / "retrieval_report.md"
    report_file.write_text("\n".join(md))
    print(f"\nReport -> {report_file}")
    print(f"Raw results -> {RETRIEVAL_RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
