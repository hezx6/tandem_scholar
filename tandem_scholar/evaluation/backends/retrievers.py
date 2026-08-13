"""
retrievers.py — 统一检索后端。

将 纯向量 / 纯 BM25 / 混合检索(α) 三种模式封装为一致接口，保证公平对比：
  - 统一输入：query, mode, top_k
  - 统一输出：list[{"chunk_id", "paper_id", "text", "score"}]

⚠️ 绕过 VectorStore.search() 的 KG_MAX_CHUNKS=5 截断，直接调用原始方法
   （_vector_search_raw / _bm25_search_raw / _rrf_fuse），以获得不受限的候选池。
   这避免了 alpha=0 与纯向量路径不一致的公平性问题。
"""

from __future__ import annotations

from typing import Any

from tandem_scholar.memory.forms.flat_memory import VectorStore

from ..config import CANDIDATE_POOL, RETRIEVAL_MODES


class RetrievalBackend:
    """统一检索后端：管理连接、暴露各模式的 top-k 检索。"""

    def __init__(self) -> None:
        self._vs: VectorStore | None = None

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """建立 VectorStore 连接（幂等）。"""
        if self._vs is None:
            self._vs = VectorStore()
            self._vs.connect()
        if not self._vs.is_connected:
            raise RuntimeError("VectorStore failed to connect.")

    def close(self) -> None:
        if self._vs is not None:
            try:
                self._vs.disconnect()
            except Exception:
                pass
            self._vs = None

    # ------------------------------------------------------------------
    # 核心检索
    # ------------------------------------------------------------------
    def retrieve(self, query: str, mode: str, top_k: int = 3) -> list[dict[str, Any]]:
        """
        按模式检索，返回统一的 top-k 结果列表。

        Parameters
        ----------
        query : str
            英文查询（与语料一致）。
        mode : str
            RETRIEVAL_MODES 中的键：vector / bm25 / hybrid(0.25|0.5|0.75)。
        top_k : int
            返回条数（≤ CANDIDATE_POOL）。

        Returns
        -------
        list[dict]
            [{"chunk_id", "paper_id", "text", "score"}, ...]，按相关度降序。
        """
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown mode: {mode}. Valid: {list(RETRIEVAL_MODES)}")
        if self._vs is None:
            raise RuntimeError("Backend not connected. Call connect() first.")

        cfg = RETRIEVAL_MODES[mode]
        pool = max(top_k, min(CANDIDATE_POOL, 200))
        top_k = min(top_k, CANDIDATE_POOL)

        if not cfg["hybrid"]:
            # ── 纯向量 ──
            items = self._vs._vector_search_raw(query, pool, None)
            return [self._normalize(i) for i in items[:top_k]]

        alpha = cfg["alpha"]
        if alpha is None or alpha >= 1.0:
            # ── 纯 BM25（alpha=1）──
            items = self._vs._bm25_search_raw(query, pool, None)
            return [self._normalize(i) for i in items[:top_k]]

        # ── 混合检索：向量 + BM25 → RRF 融合 ──
        vec_items = self._vs._vector_search_raw(query, pool, None)
        bm25_items = self._vs._bm25_search_raw(query, pool, None)
        if not bm25_items:
            # BM25 无结果（如查询无有效 token）→ 退化为纯向量，并标记
            result = [self._normalize(i) for i in vec_items[:top_k]]
            for r in result:
                r["degraded"] = True
            return result

        fused = self._vs._rrf_fuse(vec_items, bm25_items, pool, alpha)
        return [self._normalize(i) for i in fused[:top_k]]

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(item: dict[str, Any]) -> dict[str, Any]:
        """统一字段：确保 chunk_id / paper_id / text / score 存在。"""
        return {
            "chunk_id": item.get("chunk_id", "?"),
            "paper_id": item.get("paper_id", "?"),
            "text": item.get("text", ""),
            "score": item.get("score", 0.0),
            "degraded": item.get("degraded", False),
        }
