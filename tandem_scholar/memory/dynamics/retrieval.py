"""
retrieval.py — 混合检索 + LLM Rerank

统一的三层降级检索策略 + LLM 重排序：

  Layer 1: 图谱检索 (GraphStore.search_entity)
      ↓ miss
  Layer 2: 向量检索 (VectorStore.search)
      ↓ miss
  Layer 3: 外部 API (arXiv/Semantic Scholar)

所有命中结果经 LLM rerank 后返回最优排列。

设计原则："图谱优先，向量兜底，API 保底，LLM 精选"

Usage::

    ret = RetrievalEngine()
    result = ret.retrieve("What is the LoRA method?")
    result = ret.retrieve("Compare DistServe and Splitwise", strategy="comparison")
"""

from __future__ import annotations

import json
from typing import Any

from tandem_scholar.config import KG_MAX_CHUNKS

# ---------------------------------------------------------------------------
# LLM Rerank prompt
# ---------------------------------------------------------------------------
_RERANK_PROMPT = """You are a ranking assistant for academic paper retrieval.
Given a user query and a list of candidate text chunks, rank them by relevance.

## User Query
{query}

## Candidates
{candidates}

## Instructions
Output ONLY a JSON array of indices (0-based) in descending order of relevance.
Example: [3, 0, 5, 2, 1, 4]

Choose the output that is MOST relevant to the query. Prefer:
1. Chunks that directly answer the query
2. Chunks containing quantitative data or specific claims
3. Chunks from more authoritative/recent papers
4. Diverse perspectives (avoid ranking similar chunks all at the top)

Output ONLY the JSON array, nothing else:"""


class RetrievalEngine:
    """
    混合检索引擎：三层降级 + LLM rerank。

    替代了原来 search-paper/SKILL.md 中的手动三层策略。
    """

    def __init__(
        self,
        llm_client=None,
        llm_model: str = "",
    ) -> None:
        self._llm_client = llm_client
        self._llm_model = llm_model

    # ------------------------------------------------------------------
    # LLM client (lazy)
    # ------------------------------------------------------------------
    def _get_llm(self):
        if self._llm_client is not None:
            return self._llm_client, self._llm_model
        try:
            from tandem_scholar.core.model_router import ModelRouter
            from tandem_scholar.config import CLOUD_MODEL

            router = ModelRouter()
            if router.cloud_client is None:
                raise RuntimeError("No cloud client available")
            return router.cloud_client, CLOUD_MODEL
        except Exception:
            raise RuntimeError("Cannot initialize LLM for rerank. " "Pass llm_client explicitly or configure CLOUD_API_KEY.")

    # ------------------------------------------------------------------
    # 主检索入口
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        vector_store=None,
        graph_store=None,
        hierarchical=None,
        top_k: int = 5,
        strategy: str = "auto",
        rerank: bool = True,
    ) -> dict[str, Any]:
        """
        统一的三层降级检索。

        Parameters
        ----------
        query : str
            自然语言查询。
        vector_store : VectorStore | None
        graph_store : GraphStore | None
        hierarchical : HierarchicalSummary | None
        top_k : int
            最终返回的最大结果数。
        strategy : str
            检索策略：
            - "auto": 自动选择（先图谱后向量）
            - "graph_first": 仅图谱
            - "vector_first": 仅向量
            - "comparison": 对比模式（优先探索关系）
        rerank : bool
            是否启用 LLM rerank。

        Returns
        -------
        dict
            {
                "query": str,
                "results": [...],      # rerank 后的最终结果
                "sources": [...],       # 命中的数据源
                "layer_hit": int,       # 命中层级 (1/2/3)
            }
        """
        all_candidates: list[dict] = []
        sources: list[str] = []
        layer_hit = 0

        # ── Layer 1: Graph ──
        if strategy in ("auto", "graph_first", "comparison") and graph_store and graph_store.is_connected:
            if strategy == "comparison":
                # 尝试解析 "A vs B" 格式
                parts = self._parse_comparison(query)
                if parts:
                    g_result = graph_store.explore_relation(parts[0], parts[1])
                    if g_result.get("paths"):
                        all_candidates.extend(self._graph_to_candidates(g_result))
                        sources.append("graph(relation)")
                        layer_hit = 1
            else:
                g_result = graph_store.search_entity(query, top_k=top_k)
                if g_result.get("entities"):
                    all_candidates.extend(self._entities_to_candidates(g_result))
                    sources.append("graph(entity)")
                    layer_hit = 1

        # ── Layer 2: Vector ──
        if (not all_candidates or strategy == "vector_first") and vector_store and vector_store.is_connected:
            v_result = vector_store.search(query, top_k=top_k * 2)
            chunks = v_result.get("chunks", [])
            if chunks:
                all_candidates.extend(
                    {
                        "source": "vector",
                        "paper_id": c.get("paper_id", "?"),
                        "text": c.get("text", ""),
                        "score": c.get("score", 0),
                    }
                    for c in chunks
                )
                sources.append("vector")
                if layer_hit == 0:
                    layer_hit = 2

        # ── Layer 3: Hierarchical ──
        if not all_candidates and hierarchical:
            h_result = hierarchical.search_key_points(query)
            if h_result:
                for h in h_result:
                    for pt in h.get("matched_points", []):
                        all_candidates.append(
                            {
                                "source": "hierarchical",
                                "paper_id": h.get("paper_id", "?"),
                                "title": h.get("title", ""),
                                "text": pt,
                                "score": 0.5,
                            }
                        )
                sources.append("hierarchical")
                if layer_hit == 0:
                    layer_hit = 3

        # ── Dedup by text ──
        all_candidates = self._deduplicate(all_candidates)

        # ── LLM Rerank ──
        if rerank and len(all_candidates) > 1:
            reranked = self._llm_rerank(query, all_candidates, top_k)
        else:
            reranked = all_candidates[:top_k]

        return {
            "query": query,
            "results": reranked,
            "sources": sources,
            "layer_hit": layer_hit,
            "total_candidates": len(all_candidates),
        }

    # ------------------------------------------------------------------
    # 便捷检索方法
    # ------------------------------------------------------------------
    def retrieve_with_factual(
        self,
        query: str,
        factual_memory,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        使用 FactualMemory 进行集成检索。

        FactualMemory 已经聚合了 vector + graph + hierarchical，
        这里只需 rerank 其合并结果。
        """
        fm_result = factual_memory.query(query, vector_k=top_k * 2, graph_k=top_k)

        all_candidates: list[dict] = []

        # Graph entities
        for ent in fm_result.get("graph_results", {}).get("entities") or []:
            papers = ent.get("paper_ids", [])
            all_candidates.append(
                {
                    "source": "graph",
                    "paper_id": papers[0] if papers else "?",
                    "text": f"{ent['name']} [{ent.get('type', '?')}]: {ent.get('summary', '')}",
                    "score": 0.7,
                }
            )

        # Vector chunks
        for ch in fm_result.get("vector_results", {}).get("chunks") or []:
            all_candidates.append(
                {
                    "source": "vector",
                    "paper_id": ch.get("paper_id", "?"),
                    "text": ch.get("text", ""),
                    "score": ch.get("score", 0),
                }
            )

        # Hierarchical
        for h in fm_result.get("hierarchical_results") or []:
            for pt in h.get("matched_points", [])[:2]:
                all_candidates.append(
                    {
                        "source": "hierarchical",
                        "paper_id": h.get("paper_id", "?"),
                        "text": pt,
                        "score": 0.4,
                    }
                )

        all_candidates = self._deduplicate(all_candidates)
        reranked = self._llm_rerank(query, all_candidates, top_k) if len(all_candidates) > 1 else all_candidates[:top_k]

        return {
            "query": query,
            "results": reranked,
            "total_candidates": len(all_candidates),
        }

    # ------------------------------------------------------------------
    # LLM Rerank
    # ------------------------------------------------------------------
    def _llm_rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """
        使用 LLM 对候选列表重排序。

        将候选 chunks 编号后发送给 LLM，让其返回相关性排序。
        """
        if len(candidates) <= 1:
            return candidates[:top_k]

        try:
            client, model = self._get_llm()

            # 构建候选文本（截断以控制 token）
            candidate_strs = []
            for i, c in enumerate(candidates):
                text = c.get("text", "")[:300]
                candidate_strs.append(f"[{i}] {text}")

            prompt = _RERANK_PROMPT.format(
                query=query,
                candidates="\n\n".join(candidate_strs),
            )

            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=500,
            )

            raw = response.choices[0].message.content.strip()
            # Parse JSON array
            import re

            match = re.search(r"\[[\d,\s]+\]", raw)
            if match:
                ranking = json.loads(match.group(0))
                reranked = [candidates[i] for i in ranking if 0 <= i < len(candidates)]
                return reranked[:top_k]

        except Exception:
            pass  # Rerank 失败时退回原始排序

        # Fallback: 按原始 score 排序
        candidates.sort(key=lambda c: c.get("score", 0), reverse=True)
        return candidates[:top_k]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_comparison(query: str) -> tuple[str, str] | None:
        """尝试解析 "A vs B" 格式的对比查询。"""
        import re

        for sep in [" vs ", " versus ", " compared to ", " and "]:
            parts = query.split(sep, 1)
            if len(parts) == 2:
                return parts[0].strip(), parts[1].strip()
        # Try "Compare A and B"
        m = re.match(r"compare\s+(.+?)\s+and\s+(.+)", query, re.IGNORECASE)
        if m:
            return m.group(1).strip(), m.group(2).strip()
        return None

    @staticmethod
    def _entities_to_candidates(g_result: dict) -> list[dict]:
        """将图谱实体结果转为候选列表。"""
        candidates = []
        for ent in g_result.get("entities", []):
            papers = ent.get("paper_ids", [])
            text = f"{ent['name']} [{ent.get('type', '?')}]: {ent.get('summary', '')}"
            if ent.get("relations"):
                rel_texts = [f"{r.get('type', '?')} → {r.get('target', '?')}" for r in ent["relations"][:3]]
                text += " | Relations: " + "; ".join(rel_texts)
            candidates.append(
                {
                    "source": "graph",
                    "paper_id": papers[0] if papers else "?",
                    "text": text,
                    "score": 0.8,
                }
            )
        return candidates

    @staticmethod
    def _graph_to_candidates(g_result: dict) -> list[dict]:
        """将图谱关系路径转为候选列表。"""
        candidates = []
        for path in g_result.get("paths", []):
            nodes = path.get("nodes", [])
            edges = path.get("edges", [])
            node_names = " → ".join(n.get("name", "?") for n in nodes)
            edge_descs = "; ".join(f"{e.get('type', '?')}: {e.get('description', '')[:100]}" for e in edges)
            candidates.append(
                {
                    "source": "graph(relation)",
                    "paper_id": "?",
                    "text": f"Path: {node_names}\nDetails: {edge_descs}",
                    "score": 0.75,
                }
            )
        return candidates

    @staticmethod
    def _deduplicate(candidates: list[dict]) -> list[dict]:
        """基于文本相似度去重（简单的前缀匹配）。"""
        seen: set[str] = set()
        unique = []
        for c in candidates:
            # 用文本前 80 字符作为去重 key
            key = c.get("text", "")[:80].strip().lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(c)
        return unique
