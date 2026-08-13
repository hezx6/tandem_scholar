"""
retrieval_metrics.py — 检索侧指标（自实现）。

基于 golden chunk 集合的重叠度量，精确、可复现、无 LLM 成本：
  - Recall@K : 命中的相关 chunk 数 / 相关 chunk 总数
  - MRR      : 第一个相关 chunk 排名的倒数均值
  - Precision@K : 命中的相关 chunk 数 / K（辅助参考）

RAGAS 的 context_recall/precision 是 LLM 语义判断，不替代上述 id 重叠度量，
可在生成侧作为补充参考。
"""

from __future__ import annotations


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Recall@K：前 K 个检索结果中相关 chunk 占比。"""
    if not relevant_ids:
        return 0.0
    hit = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hit / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Precision@K：前 K 个结果中相关 chunk 占比（辅助）。"""
    if k == 0:
        return 0.0
    hit = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hit / min(k, len(retrieved_ids[:k])) if retrieved_ids[:k] else 0.0


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """MRR：第一个相关 chunk 的 reciprocal rank；无命中返回 0。"""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(retrieved_ids: list[str], relevant_ids: set[str], k_values: list[int]) -> dict[str, float]:
    """汇总一个查询在所有 K 值下的检索侧指标。"""
    out: dict[str, float] = {"mrr": mrr(retrieved_ids, relevant_ids)}
    for k in k_values:
        out[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        out[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
    return out
