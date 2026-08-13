"""
run_generation_eval.py — 生成侧评估（RAGAS Faithfulness / Answer Relevancy）。

流程（每题 × 模式）：
  1. 检索 top_k 个 chunk（当前模式）
  2. 云端 LLM 基于检索上下文生成答案（固定 prompt，temperature=0）
  3. RAGAS 评判 faithfulness（答案是否被上下文支撑）+ answer_relevancy（答案是否切题）

特性：
  - 断点续跑：已完成 (qid, mode) 从结果文件恢复，重跑跳过
  - 有限并发（--concurrency，默认 4）控制限流
  - RAGAS 内部 LLM 评判走 DiskCacheBackend 持久缓存，重复运行零成本

用法：
  uv run python -m tandem_scholar.evaluation.pipeline.run_generation_eval
  uv run python -m tandem_scholar.evaluation.pipeline.run_generation_eval --modes vector bm25 'hybrid(0.5)' --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

from .._compat import apply_ragas_compat

apply_ragas_compat()  # noqa: E402

from openai import AsyncOpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.embeddings import HuggingFaceEmbeddings  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import AnswerRelevancy, Faithfulness  # noqa: E402

from ...config import DEVICE  # noqa: E402
from ..backends.retrievers import RetrievalBackend  # noqa: E402
from ..config import (  # noqa: E402
    EMBEDDING_MODEL,
    GENERATION_MODES,
    GENERATION_SYSTEM_PROMPT,
    GENERATION_TOP_K,
    GENERATION_RESULTS_FILE,
    JUDGE_API_KEY,
    JUDGE_BASE_URL,
    JUDGE_MODEL,
    JUDGE_TEMPERATURE,
    QUESTIONS_FILE,
    RAGAS_CACHE_DIR,
    REPORTS_DIR,
)
from ..dataset.review_dataset import _load  # noqa: E402


def _mean(vals: list[float]) -> float:
    return statistics.mean(vals) if vals else 0.0


def _fmt_table(records: list[dict], modes: list[str], difficulties: list[str] | None) -> str:
    keys = ["faithfulness", "answer_relevancy"]
    rows = ["| Mode | **faithfulness** | **answer_relevancy** |", "|---|---|---|"]
    for mode in modes:
        subset = [r for r in records if r["mode"] == mode and (difficulties is None or r["difficulty"] in difficulties)]
        vals = " | ".join(f"{_mean([r[k] for r in subset]):.3f}" for k in keys)
        rows.append(f"| {mode} | {vals} |")
    return "\n".join(rows)


def _fmt_latex(records: list[dict], modes: list[str], difficulties: list[str] | None) -> str:
    keys = ["faithfulness", "answer_relevancy"]
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Mode & Faithfulness & Answer Relevancy \\\\",
        "\\midrule",
    ]
    for mode in modes:
        subset = [r for r in records if r["mode"] == mode and (difficulties is None or r["difficulty"] in difficulties)]
        vals = " & ".join(f"{_mean([r[k] for r in subset]):.3f}" for k in keys)
        lines.append(f"{mode} & {vals} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(f"\\caption{{Generation metrics (difficulties: {difficulties or 'all'}).}}")
    lines.append("\\label{tab:generation}")
    lines.append("\\end{table}")
    return "\n".join(lines)


async def _score_with_retry(coro_factory, attempts: int = 3):
    """LLM 结构化输出偶发截断，重试几次。"""
    import time as _time

    for i in range(attempts):
        try:
            return await coro_factory()
        except Exception as exc:  # noqa: BLE001
            if i == attempts - 1:
                raise
            _time.sleep(1.5 * (i + 1))
    raise RuntimeError("unreachable")


async def evaluate_sample(
    backend: RetrievalBackend,
    client: AsyncOpenAI,
    faithfulness: Faithfulness,
    answer_relevancy: AnswerRelevancy,
    q: dict,
    mode: str,
    top_k: int,
    sem: asyncio.Semaphore,
) -> dict:
    """检索 → 生成 → 评判。返回一条结果记录。"""
    async with sem:
        retrieved = backend.retrieve(q["question"], mode, top_k=top_k)
        contexts = [c["text"] for c in retrieved]

        # 生成答案
        resp = await client.chat.completions.create(
            model=JUDGE_MODEL,
            temperature=0,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n\n" + "\n\n---\n\n".join(contexts) + f"\n\nQuestion: {q['question']}"},
            ],
        )
        answer = resp.choices[0].message.content or ""

        # RAGAS 评判（带重试）
        fs = await _score_with_retry(lambda: faithfulness.ascore(q["question"], answer, contexts))
        ar = await _score_with_retry(lambda: answer_relevancy.ascore(q["question"], answer))

        return {
            "qid": q.get("id", q["question"][:30]),
            "question": q["question"],
            "difficulty": q["difficulty"],
            "mode": mode,
            "retrieved_papers": sorted({c["paper_id"] for c in retrieved}),
            "context_count": len(contexts),
            "answer": answer,
            "faithfulness": fs.value if fs.value is not None else float("nan"),
            "answer_relevancy": ar.value if ar.value is not None else float("nan"),
        }


async def run_all(
    backend: RetrievalBackend,
    client: AsyncOpenAI,
    questions: list[dict],
    modes: list[str],
    top_k: int,
    concurrency: int,
    existing: dict[str, dict],
) -> list[dict]:
    # 构造指标（共享 llm + embeddings，RAGAS 内部持久缓存到项目内目录）
    cache = DiskCacheBackend(cache_dir=str(RAGAS_CACHE_DIR))
    llm = llm_factory(JUDGE_MODEL, client=client, temperature=JUDGE_TEMPERATURE, cache=cache, max_tokens=4096)
    emb = HuggingFaceEmbeddings(model=EMBEDDING_MODEL, device=DEVICE, normalize_embeddings=True)
    faithfulness = Faithfulness(llm=llm)
    answer_relevancy = AnswerRelevancy(llm=llm, embeddings=emb)

    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    tasks = []
    for mode in modes:
        for q in questions:
            key = (q.get("id", q["question"][:30]), mode)
            if key in existing:
                results.append(existing[key])
                continue
            tasks.append((mode, q, evaluate_sample(backend, client, faithfulness, answer_relevancy, q, mode, top_k, sem)))

    print(f"Pending evaluations: {len(tasks)} (resumed {len(existing)} from cache)", flush=True)
    done = 0
    for mode, q, coro in tasks:
        try:
            rec = await coro
            results.append(rec)
            done += 1
            if done % 5 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] {mode} {rec['question'][:50]} | f={rec['faithfulness']:.2f} ar={rec['answer_relevancy']:.2f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  !! failed {mode} q={q['question'][:40]}: {str(exc)[:120]}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Generation-side evaluation (RAGAS).")
    parser.add_argument("--questions", type=str, default=str(QUESTIONS_FILE))
    parser.add_argument("--modes", nargs="+", default=GENERATION_MODES)
    parser.add_argument("--top-k", type=int, default=GENERATION_TOP_K)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--clear-cache", action="store_true", help="wipe the RAGAS judge cache before running")
    args = parser.parse_args()

    if args.clear_cache and RAGAS_CACHE_DIR.exists():
        import shutil

        shutil.rmtree(RAGAS_CACHE_DIR)
        print(f"Cleared RAGAS cache: {RAGAS_CACHE_DIR}")

    questions = [q for q in _load(Path(args.questions)) if q.get("reviewed", True)]
    if not questions:
        print(f"No reviewed questions in {args.questions}.")
        return 1

    # 断点续跑：加载已有结果
    existing: dict[tuple[str, str], dict] = {}
    if GENERATION_RESULTS_FILE.exists():
        for line in GENERATION_RESULTS_FILE.read_text().splitlines():
            r = json.loads(line)
            existing[(r["qid"], r["mode"])] = r
        print(f"Loaded {len(existing)} cached results from {GENERATION_RESULTS_FILE}")

    backend = RetrievalBackend()
    backend.connect()
    client = AsyncOpenAI(base_url=JUDGE_BASE_URL, api_key=JUDGE_API_KEY)

    try:
        results = asyncio.run(run_all(backend, client, questions, args.modes, args.top_k, args.concurrency, existing))
    finally:
        backend.close()

    # 写出（去重，覆盖）
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str]] = set()
    uniq: list[dict] = []
    for r in results:
        k = (r["qid"], r["mode"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    with GENERATION_RESULTS_FILE.open("w") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 报告
    md = ["# Generation-Side Evaluation Report (RAGAS)", ""]
    md.append(f"Dataset: {len(questions)} questions | modes: {args.modes} | top_k: {args.top_k}")
    md.append("")
    md.append("## Overall")
    md.append(_fmt_table(uniq, args.modes, None))
    md.append("")
    for diff in ["easy", "medium", "hard"]:
        md.append(f"## {diff.capitalize()}")
        md.append(_fmt_table(uniq, args.modes, [diff]))
        md.append("")

    # 失败案例：faithfulness < 0.5
    weak = [r for r in uniq if r["faithfulness"] < 0.5]
    if weak:
        md.append("## Low-faithfulness samples (<0.5)")
        for r in sorted(weak, key=lambda x: x["faithfulness"])[:10]:
            md.append(f"- [{r['mode']}] {r['question'][:90]} | f={r['faithfulness']:.2f} ar={r['answer_relevancy']:.2f}")
        md.append("")

    md.append("## LaTeX table")
    md.append("```latex")
    md.append(_fmt_latex(uniq, args.modes, None))
    md.append("```")
    md.append("")

    report_file = REPORTS_DIR / "generation_report.md"
    report_file.write_text("\n".join(md))
    print(f"\nReport -> {report_file}")
    print(f"Results -> {GENERATION_RESULTS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
