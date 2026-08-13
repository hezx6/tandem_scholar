"""
evaluation — RAGAS 检索 + 生成评估流水线。

对比 纯向量 / 纯 BM25 / 混合检索(α) 三种检索模式：
  - 检索侧：Recall@K, MRR（自实现，基于 golden chunk 集合）
  - 生成侧：Faithfulness, Answer Relevancy（ragas 0.4.3）

⚠️ 任何评估脚本在 import ragas 之前必须先调用 _compat.apply_ragas_compat()。
"""

from __future__ import annotations

from ._compat import apply_ragas_compat

apply_ragas_compat()

__all__ = ["apply_ragas_compat"]
