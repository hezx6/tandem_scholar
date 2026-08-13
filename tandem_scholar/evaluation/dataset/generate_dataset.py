"""
generate_dataset.py — 半自动测试集生成。

流程：
  1. 从 ChromaDB 读取全部 chunk，按 paper_id 分组
  2. 依难度选取 1-2 篇论文的 chunk 作为「生成依据」
  3. 调用云端 LLM 基于这些 chunk 生成 问题 + golden 答案 + 难度
  4. 自动标定 golden_chunk_ids（= 生成依据的 chunk id）
  5. 输出 questions.draft.jsonl，供人工审核后确认

用法：
  # 先跑 2-3 个示例（每种难度各 1）供审核格式
  uv run python -m tandem_scholar.evaluation.dataset.generate_dataset --sample 1 --difficulty all
  # 批量生成（默认 15/20/15）
  uv run python -m tandem_scholar.evaluation.dataset.generate_dataset --difficulty all
  # 分难度生成（追加模式）
  uv run python -m tandem_scholar.evaluation.dataset.generate_dataset --difficulty hard --count 15
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import (
    DATASET_DIR,
    DIFFICULTY_TARGETS,
    DRAFT_QUESTIONS_FILE,
    JUDGE_API_KEY,
    JUDGE_BASE_URL,
    JUDGE_MODEL,
)
from .._compat import apply_ragas_compat

apply_ragas_compat()  # noqa: E402 — 必须在导入 ragas 前执行

# ---------------------------------------------------------------------------
# 语料加载
# ---------------------------------------------------------------------------


def load_corpus() -> dict[str, list[dict[str, Any]]]:
    """从 ChromaDB 读取全部 chunk，返回 {paper_id: [chunk...]}。"""
    from tandem_scholar.memory.forms.flat_memory import VectorStore

    vs = VectorStore()
    vs.connect()
    col = vs._collection
    groups: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    batch = 500
    while True:
        data = col.get(offset=offset, limit=batch, include=["documents", "metadatas"])
        if not data["ids"]:
            break
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            m = meta or {}
            paper_id = m.get("paper_id", "?")
            groups.setdefault(paper_id, []).append({"chunk_id": cid, "text": doc, "chunk_index": m.get("chunk_index", 0), "paper_id": paper_id})
        offset += batch
        if len(data["ids"]) < batch:
            break
    try:
        vs.disconnect()
    except Exception:
        pass
    # 排序保证确定性
    for pid in groups:
        groups[pid].sort(key=lambda c: c["chunk_index"])
    return groups


# ---------------------------------------------------------------------------
# 难度 → 选取策略
# ---------------------------------------------------------------------------


def select_context(
    groups: dict[str, list[dict[str, Any]]],
    difficulty: str,
    rng: random.Random,
    max_chars: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    按难度选取生成依据的 chunk。

    Returns
    -------
    (chunks, source_paper_ids)
    """
    papers = [p for p in groups if groups[p]]
    if difficulty == "easy":
        pid = rng.choice(papers)
        chunk = rng.choice(groups[pid])
        return [chunk], [pid]
    if difficulty == "medium":
        pid = rng.choice(papers)
        chunks = groups[pid]
        if len(chunks) >= 2:
            i = rng.randrange(len(chunks) - 1)
            return [chunks[i], chunks[i + 1]], [pid]
        return [chunks[0]], [pid]
    if difficulty == "hard":
        # 跨两篇论文各取 1 chunk，构造对比/综合题
        pid_a, pid_b = rng.sample(papers, 2)
        return [rng.choice(groups[pid_a]), rng.choice(groups[pid_b])], [pid_a, pid_b]
    raise ValueError(f"Unknown difficulty: {difficulty}")


def _truncate_chunk(chunk: dict[str, Any], max_chars: int) -> str:
    text = chunk["text"]
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


# ---------------------------------------------------------------------------
# LLM 生成
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are building an evaluation dataset for a RAG system that retrieves from a corpus of research papers on efficient LLM inference (FlashAttention, PagedAttention, Speculative Decoding, MoE, KV cache, edge inference, etc.).

Given the CONTEXT chunks below, generate exactly ONE question and its golden answer.

STRICT RULES:
1. The question MUST be answerable using ONLY the provided context chunks. Do not require outside knowledge.
2. The question must be natural, self-contained (no phrases like "according to the chunk"), and realistic for a researcher reading these papers.
3. Difficulty:
   - easy: answer is in a single chunk and uses the exact key terms (keywords match well).
   - medium: answer requires synthesizing information across multiple chunks of the SAME paper.
   - hard: answer requires comparing/synthesizing across MULTIPLE papers, OR uses paraphrase/synonyms/indirect wording of the key terms (so keyword search struggles).
4. golden_answer must be concise (1-4 sentences), factual, and derived ONLY from the context.

Return STRICT JSON (no markdown fences), with exactly these fields:
{"question": string, "golden_answer": string, "difficulty": "easy"|"medium"|"hard", "reason": string}"""


def generate_one(
    llm: ChatOpenAI,
    chunks: list[dict[str, Any]],
    max_chars: int,
    difficulty: str,
) -> dict[str, Any]:
    """调用云端 LLM 生成一个问题。返回含 golden 字段的 dict。"""
    context = "\n\n---\n\n".join(f"[{i + 1}] (paper: {c['paper_id']})\n{_truncate_chunk(c, max_chars)}" for i, c in enumerate(chunks))
    # hard 强制跨论文综合：防止 LLM 只依赖单篇论文产出『伪 hard 题』
    hard_hint = ""
    if difficulty == "hard":
        hard_hint = (
            "\n\nNOTE — HARD question: the context contains chunks from TWO DIFFERENT papers. "
            "Your question MUST require combining or comparing information from BOTH papers. "
            "Your golden_answer MUST explicitly reference findings from both papers (not just one). "
            "If the question can be answered from a single paper's chunk alone, it is NOT hard — revise it."
        )
    user_msg = f"CONTEXT:\n{context}\n\nGenerate the question and golden answer as JSON.{hard_hint}"

    resp = llm.invoke([SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_msg)])
    raw = resp.content.strip()
    # 容错解析：去掉可能的 markdown 围栏
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:]
    parsed = json.loads(raw)
    return parsed


def make_record(chunks: list[dict[str, Any]], parsed: dict[str, Any], target_difficulty: str) -> dict[str, Any]:
    """
    组装一条数据集记录。

    难度以「请求目标难度」为准（chunk 已按目标难度选取），
    LLM 自报难度仅作一致性校验字段 llm_difficulty，供人工审核参考。
    """
    return {
        "difficulty": target_difficulty,
        "llm_difficulty": parsed.get("difficulty", ""),
        "question": parsed["question"],
        "golden_answer": parsed["golden_answer"],
        "golden_paper_ids": sorted({c["paper_id"] for c in chunks}),
        "golden_chunk_ids": [c["chunk_id"] for c in chunks],
        "source_chunk_ids": [c["chunk_id"] for c in chunks],
        "reason": parsed.get("reason", ""),
        "reviewed": False,  # 人工审核标记
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_counts(difficulty: str, count: int | None) -> dict[str, int]:
    if count is not None:
        return {difficulty: count}
    if difficulty == "all":
        return dict(DIFFICULTY_TARGETS)
    return {difficulty: DIFFICULTY_TARGETS[difficulty]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate semi-automated eval dataset (English).")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"], default="all")
    parser.add_argument("--count", type=int, default=None, help="override count for this difficulty")
    parser.add_argument("--sample", type=int, default=0, help="generate this many per difficulty (quick preview)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=1800, help="max chars per chunk sent to LLM")
    parser.add_argument("--append", action="store_true", help="append to existing draft file")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    print("Loading corpus from ChromaDB ...", flush=True)
    groups = load_corpus()
    print(f"  {len(groups)} papers, {sum(len(v) for v in groups.values())} chunks", flush=True)

    difficulties = ["easy", "medium", "hard"] if args.difficulty == "all" else [args.difficulty]
    counts = _resolve_counts(args.difficulty, args.count)
    if args.sample:
        for d in difficulties:
            counts[d] = min(args.sample, counts.get(d, args.sample))

    llm = ChatOpenAI(
        model=JUDGE_MODEL,
        base_url=JUDGE_BASE_URL,
        api_key=JUDGE_API_KEY,
        temperature=0.4,  # 生成阶段允许少量随机性以丰富问题
    )

    # 读取已有记录（追加模式）
    existing: list[dict[str, Any]] = []
    if args.append and DRAFT_QUESTIONS_FILE.exists():
        with DRAFT_QUESTIONS_FILE.open() as f:
            existing = [json.loads(line) for line in f if line.strip()]

    records: list[dict[str, Any]] = list(existing)
    total = sum(counts.values())
    done = 0
    for difficulty in difficulties:
        n = counts.get(difficulty, 0)
        for _ in range(n):
            done += 1
            # 选 chunk
            chunks, _ = select_context(groups, difficulty, rng, args.max_chars)
            # 调用 LLM（带重试）
            parsed = None
            for attempt in range(3):
                try:
                    parsed = generate_one(llm, chunks, args.max_chars, difficulty)
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"  [retry {attempt + 1}] {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                    time.sleep(2)
            if parsed is None:
                print(f"  !! failed for difficulty={difficulty} (skipped)", flush=True)
                continue
            rec = make_record(chunks, parsed, difficulty)
            records.append(rec)
            print(f"  [{done}/{total}] {rec['difficulty']:6s} {rec['question'][:70]}", flush=True)

    # 写出
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with DRAFT_QUESTIONS_FILE.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    from collections import Counter

    dist = Counter(r["difficulty"] for r in records)
    print(f"\nWrote {len(records)} records -> {DRAFT_QUESTIONS_FILE}")
    print(f"Difficulty distribution: {dict(dist)}")
    print("\nNOTE: these are DRAFT. Review & confirm golden_chunk_ids/difficulty,")
    print("      then set reviewed=true before running evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
