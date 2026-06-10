"""
factual.py — 事实记忆（论文知识）

聚合三种记忆形式的统一查询接口：
  - flat_memory  (VectorStore)   → 向量语义检索
  - planar_memory (GraphStore)    → 图谱实体检索
  - hierarchical  (HierarchicalSummary) → 摘要要点检索

提供统一的 query() 方法，内部并行查询多个源并合并结果。
"""

from __future__ import annotations

from typing import Any

from tandem_scholar.memory.forms.flat_memory import VectorStore
from tandem_scholar.memory.forms.planar_memory import GraphStore
from tandem_scholar.memory.forms.hierarchical import HierarchicalSummary


class FactualMemory:
    """
    统一的事实查询接口，聚合向量、图谱、摘要三种记忆形式。

    Usage::

        fm = FactualMemory()
        fm.connect()                     # 连接所有后端
        result = fm.query("LoRA")        # 多源并行查询
        ctx = fm.context_section()        # system prompt 注入
    """

    def __init__(self) -> None:
        self._vector: VectorStore | None = None
        self._graph: GraphStore | None = None
        self._hierarchical: HierarchicalSummary | None = None
        self._connected = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def connect(
        self,
        vector: VectorStore | None = None,
        graph: GraphStore | None = None,
        hierarchical: HierarchicalSummary | None = None,
    ) -> str:
        """
        连接各后端。可传入已初始化的实例，或自动创建。

        自动创建时，连接失败的后端会被跳过（标注为不可用）。
        """
        msgs: list[str] = []

        # Vector
        if vector is not None:
            self._vector = vector
            msgs.append("VectorStore (injected)")
        else:
            try:
                self._vector = VectorStore()
                self._vector.connect()
                msgs.append(f"VectorStore ({self._vector.count} chunks)")
            except Exception as e:
                msgs.append(f"VectorStore unavailable: {e}")

        # Graph
        if graph is not None:
            self._graph = graph
            msgs.append("GraphStore (injected)")
        else:
            try:
                self._graph = GraphStore()
                self._graph.connect()
                stats = self._graph.get_stats()
                msgs.append(f"GraphStore ({stats.get('papers', 0)} papers)")
            except Exception as e:
                msgs.append(f"GraphStore unavailable: {e}")

        # Hierarchical
        if hierarchical is not None:
            self._hierarchical = hierarchical
            msgs.append("HierarchicalSummary (injected)")
        else:
            try:
                self._hierarchical = HierarchicalSummary()
                msgs.append(f"HierarchicalSummary ({self._hierarchical.count} cached)")
            except Exception as e:
                msgs.append(f"HierarchicalSummary unavailable: {e}")

        self._connected = any([self._vector is not None, self._graph is not None, self._hierarchical is not None])
        return "FactualMemory: " + " | ".join(msgs)

    @property
    def is_connected(self) -> bool:
        return self._connected

    # ------------------------------------------------------------------
    # 统一查询
    # ------------------------------------------------------------------
    def query(
        self,
        query_text: str,
        vector_k: int = 3,
        graph_k: int = 5,
        include_vector: bool = True,
        include_graph: bool = True,
        include_hierarchical: bool = True,
    ) -> dict[str, Any]:
        """
        多源并行查询，返回聚合结果。

        Parameters
        ----------
        query_text : str
            自然语言查询。
        vector_k : int
            向量检索返回的最大 chunk 数。
        graph_k : int
            图谱检索返回的最大实体数。
        include_* : bool
            是否包含对应来源的结果。

        Returns
        -------
        dict
            {
                "query": str,
                "vector_results": {...} | None,
                "graph_results": {...} | None,
                "hierarchical_results": [...] | None,
                "merged_summary": str
            }
        """
        result: dict[str, Any] = {"query": query_text}

        # Vector search
        if include_vector and self._vector and self._vector.is_connected:
            result["vector_results"] = self._vector.search(query_text, top_k=vector_k)
        else:
            result["vector_results"] = None

        # Graph entity search
        if include_graph and self._graph and self._graph.is_connected:
            result["graph_results"] = self._graph.search_entity(query_text, top_k=graph_k)
        else:
            result["graph_results"] = None

        # Hierarchical key-point search
        if include_hierarchical and self._hierarchical:
            result["hierarchical_results"] = self._hierarchical.search_key_points(query_text)
        else:
            result["hierarchical_results"] = None

        # Build merged summary
        result["merged_summary"] = self._build_merged_summary(result)
        return result

    def _build_merged_summary(self, result: dict) -> str:
        """将多源结果合并为一段可读文本。"""
        parts: list[str] = []

        # Graph entities
        graph = result.get("graph_results", {})
        entities = graph.get("entities", []) if graph else []
        if entities:
            parts.append("### Knowledge Graph")
            for ent in entities[:3]:
                parts.append(f"- **{ent['name']}** [{ent.get('type', '?')}]: {ent.get('summary', '')[:200]}")
                paper_ids = ent.get("paper_ids", [])
                if paper_ids:
                    parts.append(f"  Papers: {', '.join(paper_ids[:3])}")

        # Hierarchical
        hier = result.get("hierarchical_results") or []
        if hier:
            parts.append("\n### Paper Summaries")
            for h in hier[:3]:
                parts.append(f"- **{h.get('title', h.get('paper_id', '?'))}**")
                for pt in h.get("matched_points", [])[:2]:
                    parts.append(f"  • {pt[:200]}")

        # Vector chunks
        vec = result.get("vector_results", {})
        chunks = vec.get("chunks", []) if vec else []
        if chunks:
            parts.append("\n### Relevant Text Chunks")
            for i, ch in enumerate(chunks[:2], 1):
                parts.append(f"{i}. [{ch.get('paper_id', '?')}] (score: {ch.get('score', 0)})")
                parts.append(f"   {ch.get('text', '')[:300]}")

        return "\n".join(parts) if parts else "(no results)"

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def context_section(self) -> str:
        """返回事实记忆的精简摘要，用于 system prompt。"""
        sections: list[str] = ["## Factual Memory"]

        # Graph schema
        if self._graph and self._graph.is_connected:
            try:
                stats = self._graph.get_stats()
                sections.append(f"KG: {stats.get('papers', 0)} papers, " f"{sum(stats.get('entities', {}).values())} entities")
            except Exception:
                pass

        # Vector stats
        if self._vector and self._vector.is_connected:
            sections.append(f"VectorDB: {self._vector.count} chunks indexed")

        # Hierarchical
        if self._hierarchical:
            sections.append(f"Summaries: {self._hierarchical.count} papers cached")

        return "\n".join(sections) if len(sections) > 1 else ""

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------
    def search_papers_by_topic(self, topic: str) -> list[str]:
        """快速查找与某主题相关的论文 ID 列表。"""
        paper_ids: set[str] = set()

        # From graph
        if self._graph and self._graph.is_connected:
            g_result = self._graph.search_entity(topic, top_k=3)
            for ent in g_result.get("entities", []):
                paper_ids.update(ent.get("paper_ids", []))

        # From vector
        if self._vector and self._vector.is_connected:
            v_result = self._vector.search(topic, top_k=3)
            for ch in v_result.get("chunks", []):
                pid = ch.get("paper_id", "")
                if pid and pid != "?":
                    paper_ids.add(pid)

        # From hierarchical
        if self._hierarchical:
            h_result = self._hierarchical.search_key_points(topic)
            for h in h_result:
                paper_ids.add(h.get("paper_id", ""))

        return sorted(paper_ids)
