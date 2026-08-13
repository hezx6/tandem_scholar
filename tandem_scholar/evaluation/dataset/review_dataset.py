"""
review_dataset.py — 数据集审核辅助工具。

功能：
  - 默认：打印全部待审核题目的人类可读视图（供逐题核验）
  - --filter DIFFICULTY：只看某难度
  - --approve-all：将 reviewed=true 的记录导出为正式 questions.jsonl
  - --unreviewed-only：仅打印未审核记录

审核要点（每题）：
  1. difficulty 是否符合定义（easy 单 chunk 直接可答 / medium 同篇跨 chunk / hard 跨论文综合）
  2. golden_answer 是否准确、是否真正只基于 golden_chunk_ids 的内容
  3. golden_chunk_ids 是否完整（缺了就补，误标就删）
  4. question 是否自然、可仅凭 golden chunks 回答

审核后：在 draft 文件里把通过的题目 reviewed 改为 true（或删除不合格题），
再运行 --approve-all 生成正式 questions.jsonl。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..config import DRAFT_QUESTIONS_FILE, QUESTIONS_FILE


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _fmt_paper(pid: str) -> str:
    # 压缩 paper_id：2022__Dao 等__FlashAttention ... → Dao (2022)
    try:
        year, rest = pid.split("__", 1)
        author = rest.split(" 等__")[0] if " 等__" in rest else rest.split("__")[0]
        return f"{author} ({year})"
    except Exception:
        return pid


def print_review_view(records: list[dict], filter_d: str | None, unreviewed_only: bool) -> None:
    for i, r in enumerate(records, 1):
        if filter_d and r["difficulty"] != filter_d:
            continue
        if unreviewed_only and r.get("reviewed"):
            continue
        print(f"\n{'=' * 78}")
        print(f"[{i}] difficulty={r['difficulty']}  llm={r.get('llm_difficulty','')}  reviewed={r.get('reviewed', False)}")
        print(f"Q: {r['question']}")
        print(f"A: {r['golden_answer']}")
        print(f"papers: {', '.join(_fmt_paper(p) for p in r['golden_paper_ids'])}")
        print(f"chunks ({len(r['golden_chunk_ids'])}): {', '.join(c[:8] for c in r['golden_chunk_ids'])}")
        if r.get("reason"):
            print(f"reason: {r['reason'][:120]}")


def approve(records: list[dict]) -> int:
    approved = [r for r in records if r.get("reviewed")]
    rejected = len(records) - len(approved)
    if approved:
        QUESTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with QUESTIONS_FILE.open("w") as f:
            for r in approved:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(approved)} reviewed records -> {QUESTIONS_FILE}")
    else:
        print("No reviewed records found. Edit the draft and set reviewed=true first.")
    print(f"Pending/skipped: {rejected}")
    return 0 if approved else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Dataset review helper.")
    p.add_argument("--filter", choices=["easy", "medium", "hard"], default=None)
    p.add_argument("--unreviewed-only", action="store_true")
    p.add_argument("--approve-all", action="store_true", help="export reviewed=true records to questions.jsonl")
    p.add_argument("--draft", action="store_true", help="read from draft instead of final")
    args = p.parse_args()

    src = DRAFT_QUESTIONS_FILE if args.draft or not QUESTIONS_FILE.exists() else QUESTIONS_FILE
    records = _load(src)
    if not records:
        print(f"No records in {src}. Generate them first.")
        return 1

    if args.approve_all:
        return approve(records)

    print(f"Source: {src} ({len(records)} records)")
    print_review_view(records, args.filter, args.unreviewed_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
