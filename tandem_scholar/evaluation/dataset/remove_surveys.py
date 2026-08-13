"""
remove_surveys.py — 从 ChromaDB 语料中删除综述论文（survey/review/overview/position...）。

综述论文会引入大量泛化性、跨主题内容，导致检索被带偏（如 LLM-agent 综述抢占
向量 top-k）。本脚本按标题关键词识别综述并从向量库删除，自动重建 BM25 索引。

⚠️ ChromaDB 删除不可逆。默认 --dry-run 只打印清单，加 --execute 才真正删除。

用法：
  # 只查看将被删除的清单
  uv run python -m tandem_scholar.evaluation.dataset.remove_surveys
  # 真正执行删除
  uv run python -m tandem_scholar.evaluation.dataset.remove_surveys --execute
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

# 综述判定：标题含这些关键词即视为综述（2026-08-13 与用户确认）
SURVEY_KEYWORDS = re.compile(
    r"\b(survey|review|overview|position|tutorial|comprehensive|systematic\s+analysis)\b",
    re.IGNORECASE,
)


def collect_survey_papers() -> dict[str, int]:
    """扫描 ChromaDB，返回 {综述 paper_id: chunk 数}。"""
    from tandem_scholar.memory.forms.flat_memory import VectorStore

    vs = VectorStore()
    vs.connect()
    col = vs._collection
    counts: Counter[str] = Counter()
    offset = 0
    batch = 1000
    while True:
        data = col.get(offset=offset, limit=batch, include=["metadatas"])
        if not data["ids"]:
            break
        for meta in data["metadatas"]:
            pid = (meta or {}).get("paper_id", "?")
            if SURVEY_KEYWORDS.search(pid):
                counts[pid] += 1
        offset += batch
        if len(data["ids"]) < batch:
            break
    return dict(counts)


def collect_chunk_ids_for(survey_papers: dict[str, int]) -> list[str]:
    """收集这些综述论文的全部 chunk id。"""
    from tandem_scholar.memory.forms.flat_memory import VectorStore

    vs = VectorStore()
    vs.connect()
    col = vs._collection
    ids: list[str] = []
    offset = 0
    batch = 1000
    while True:
        data = col.get(offset=offset, limit=batch, include=["metadatas"])
        if not data["ids"]:
            break
        for cid, meta in zip(data["ids"], data["metadatas"]):
            pid = (meta or {}).get("paper_id", "?")
            if pid in survey_papers:
                ids.append(cid)
        offset += batch
        if len(data["ids"]) < batch:
            break
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove survey papers from the corpus.")
    parser.add_argument("--execute", action="store_true", help="actually delete (default is dry-run)")
    args = parser.parse_args()

    surveys = collect_survey_papers()
    print(f"Detected {len(surveys)} survey papers, {sum(surveys.values())} chunks total:")
    for pid, n in sorted(surveys.items()):
        print(f"  {n:4d} chunks  {pid[:100]}")

    if not args.execute:
        print("\n[Dry-run] Nothing deleted. Re-run with --execute to remove them.")
        return 0

    chunk_ids = collect_chunk_ids_for(surveys)
    print(f"\nDeleting {len(chunk_ids)} chunks ...")
    from tandem_scholar.memory.forms.flat_memory import VectorStore

    vs = VectorStore()
    vs.connect()
    # 分批删除（避免单次过大）
    batch = 500
    for i in range(0, len(chunk_ids), batch):
        vs.delete(chunk_ids[i : i + batch])
    remaining = vs.count
    print(f"Deleted. Remaining chunks in collection: {remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
