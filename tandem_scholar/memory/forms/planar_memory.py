"""
planar_memory.py — 图谱存储（实体关系 + 引用图）

独立的 Neo4j 图谱层。提供：
  - 学术实体检索（方法、数据集、指标、任务）
  - 实体间关系探索
  - 论文局部子图
  - 论文引用图（新增）

不负责：
  - 向量检索（见 flat_memory.py）
  - 知识抽取（见 dynamics/formation.py）
"""

from __future__ import annotations

from typing import Any

from neo4j import GraphDatabase

from tandem_scholar.config import (
    KG_MAX_HOPS,
    KG_MAX_NODES,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)


class GraphStore:
    """
    Neo4j 图谱存储，用于学术实体与关系的结构化查询。

    Usage::

        gs = GraphStore()
        gs.connect()
        gs.schema_summary()          # 注入 system prompt
        gs.search_entity("LoRA")     # 实体寻址
        gs.explore_relation("A","B") # 关系推理
        gs.get_paper_subgraph("p1")  # 单篇综述
    """

    def __init__(self) -> None:
        self._driver = None
        self._connected = False

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------
    def connect(self) -> str:
        """建立 Neo4j 连接。幂等。"""
        if self._connected:
            return "GraphStore: already connected."

        self._driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        self._driver.verify_connectivity()
        self._connected = True
        return f"GraphStore: connected ({NEO4J_URI})"

    @property
    def is_connected(self) -> bool:
        return self._connected and self._driver is not None

    def close(self) -> None:
        if self._driver:
            self._driver.close()
        self._connected = False

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def schema_summary(self) -> str:
        """
        返回图谱 schema 摘要，注入 system prompt。
        让 Agent 了解有哪些实体和论文可用。
        """
        if not self.is_connected:
            return "(Knowledge Graph unavailable — run connect first)"

        try:
            with self._driver.session() as session:
                labels = ("Method", "Dataset", "Metric", "Task")
                counts: dict[str, int] = {}
                for label in labels:
                    r = session.run(f"MATCH (e:{label}) RETURN count(e) AS c")
                    counts[label] = r.single()["c"]

                r = session.run("MATCH (p:Paper) RETURN count(p) AS c")
                paper_count = r.single()["c"]

                sample_lines: list[str] = []
                for label in labels:
                    if counts[label] > 0:
                        r = session.run(f"MATCH (e:{label}) RETURN e.name AS name LIMIT 10")
                        names = [rec["name"] for rec in r]
                        sample_lines.append(f"  {label}s ({counts[label]}): {', '.join(names)}")

                lines = [
                    "## Knowledge Graph Memory",
                    f"Papers indexed: {paper_count}",
                    f"Total entities: {sum(counts.values())}",
                    "",
                    "### Entity Overview",
                    *sample_lines,
                    "",
                    "### Available GraphRAG Tools",
                    "  - search_entity: Look up a Method/Dataset/Metric/Task",
                    "  - explore_relation: Explore relationships between two entities",
                    "  - get_paper_subgraph: Get a paper's local KG structure",
                    "  - retrieve_chunks: Search ChromaDB filtered by paper IDs",
                ]
                return "\n".join(lines)
        except Exception as exc:
            return f"(KG Memory error: {exc})"

    # ------------------------------------------------------------------
    # 实体检索
    # ------------------------------------------------------------------
    def search_entity(
        self,
        entity_name: str,
        entity_type: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        按名称搜索学术实体。返回定义 + 关联论文 + 关系。

        Used by: search_entity tool
        """
        if not self.is_connected:
            return {"error": "KG not connected"}

        top_k = min(top_k, KG_MAX_NODES)
        try:
            with self._driver.session() as session:
                label_filter = f":{entity_type}" if entity_type else ""
                query = f"""
                MATCH (e{label_filter})
                WHERE toLower(e.name) CONTAINS toLower($name)
                OPTIONAL MATCH (e)-[r:RELATES_TO]-(other)
                OPTIONAL MATCH (p:Paper)
                WHERE r.source_paper CONTAINS p.id OR p.id = e.name
                RETURN e.name AS entity_name,
                       labels(e) AS entity_labels,
                       e.summary AS summary,
                       collect(DISTINCT {{type: type(r), target: other.name, desc: r.description}}) AS relations,
                       collect(DISTINCT p.id) AS paper_ids
                LIMIT $top_k
                """
                results = []
                for rec in session.run(query, name=entity_name, top_k=top_k):
                    paper_ids = [pid for pid in rec["paper_ids"] if pid is not None]
                    relations = [r for r in (rec["relations"] or []) if r["target"] is not None]
                    results.append(
                        {
                            "name": rec["entity_name"],
                            "type": rec["entity_labels"][0] if rec["entity_labels"] else "Unknown",
                            "summary": rec["summary"] or "(no summary)",
                            "relations": relations[:KG_MAX_NODES],
                            "paper_ids": paper_ids[:top_k],
                        }
                    )
                return {"entities": results, "query": entity_name}
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # 关系探索
    # ------------------------------------------------------------------
    def explore_relation(
        self,
        source: str,
        target: str,
        relation_type: str | None = None,
    ) -> dict[str, Any]:
        """
        探索两个实体间的关系路径（1-2 跳）。

        Used by: explore_relation tool
        """
        if not self.is_connected:
            return {"error": "KG not connected"}

        try:
            with self._driver.session() as session:
                rel_filter = f":{relation_type}" if relation_type else ""
                query = f"""
                MATCH path = (s {{name: $source}})-[r:RELATES_TO{rel_filter}*1..{KG_MAX_HOPS}]-(t {{name: $target}})
                WITH path, relationships(path) AS rels, nodes(path) AS nds
                RETURN nds, rels
                LIMIT {KG_MAX_NODES}
                """
                paths = []
                for rec in session.run(query, source=source, target=target):
                    nodes_data = []
                    for n in rec["nds"]:
                        nodes_data.append(
                            {
                                "name": n.get("name", "?"),
                                "labels": list(n.labels),
                                "summary": n.get("summary", ""),
                            }
                        )
                    edges_data = []
                    for r in rec["rels"]:
                        edges_data.append(
                            {
                                "type": r.get("type", "RELATED_TO"),
                                "description": r.get("description", ""),
                            }
                        )
                    paths.append({"nodes": nodes_data, "edges": edges_data})

                if not paths:
                    return {
                        "paths": [],
                        "hint": (f"No direct path found between '{source}' and '{target}'. " "Try search_entity on each individually."),
                    }
                return {"paths": paths, "source": source, "target": target}
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # 论文子图
    # ------------------------------------------------------------------
    def get_paper_subgraph(self, paper_id: str) -> dict[str, Any]:
        """
        获取以某篇论文为中心的局部图谱结构。

        Used by: get_paper_subgraph tool
        """
        if not self.is_connected:
            return {"error": "KG not connected"}

        try:
            with self._driver.session() as session:
                query = """
                MATCH (p:Paper {id: $paper_id})
                OPTIONAL MATCH (p)-[:RELATES_TO]->(e)
                OPTIONAL MATCH (e)-[r:RELATES_TO]-(other)
                WHERE other <> p
                RETURN p.id AS paper_id,
                       p.chunk_ids AS chunk_ids,
                       collect(DISTINCT {
                           entity: e.name,
                           type: labels(e)[0],
                           summary: e.summary,
                           relation: {
                               target: other.name,
                               type: type(r),
                               desc: r.description
                           }
                       }) AS connections
                LIMIT 1
                """
                rec = session.run(query, paper_id=paper_id).single()
                if rec is None:
                    return {
                        "paper_id": paper_id,
                        "connections": [],
                        "hint": "Paper not found in KG. Has it been indexed?",
                    }

                connections = [c for c in (rec["connections"] or []) if c["entity"] is not None]
                seen: set[tuple] = set()
                unique = []
                for c in connections:
                    key = (c["entity"], c["relation"]["target"], c["relation"]["type"])
                    if key not in seen:
                        seen.add(key)
                        unique.append(c)

                return {
                    "paper_id": rec["paper_id"],
                    "chunk_count": len(rec["chunk_ids"]) if rec["chunk_ids"] else 0,
                    "connections": unique[:KG_MAX_NODES],
                }
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, Any]:
        """返回图谱统计信息。"""
        if not self.is_connected:
            return {"error": "KG not connected"}
        try:
            with self._driver.session() as session:
                r = session.run("MATCH (p:Paper) RETURN count(p) AS c")
                paper_count = r.single()["c"]
                r = session.run("MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS c")
                rel_count = r.single()["c"]
                labels = ("Method", "Dataset", "Metric", "Task")
                entity_counts = {}
                for label in labels:
                    r = session.run(f"MATCH (e:{label}) RETURN count(e) AS c")
                    entity_counts[label] = r.single()["c"]
                return {
                    "papers": paper_count,
                    "relationships": rel_count,
                    "entities": entity_counts,
                }
        except Exception as exc:
            return {"error": str(exc)}


class CitationGraph:
    """
    论文引用图 — 论文之间的引用关系。

    这是 planar_memory 的新增能力：不同于 GraphStore 的实体-关系图，
    CitationGraph 专注于 paper → cites → paper 的引用拓扑。

    Usage::

        cg = CitationGraph(graph_store)
        cg.get_cited_by("paper_id")    # 哪些论文引用了这篇
        cg.get_citations("paper_id")   # 这篇论文引用了哪些
        cg.find_related_work("paper_id")  # 共引/耦合分析
    """

    def __init__(self, graph_store: GraphStore) -> None:
        self._gs = graph_store

    @property
    def is_connected(self) -> bool:
        return self._gs.is_connected

    def ensure_cites_relation(self) -> str:
        """确保 Neo4j 中存在 CITES 关系类型（幂等创建索引）。"""
        if not self.is_connected:
            return "CitationGraph: GraphStore not connected"
        try:
            with self._gs._driver.session() as session:
                # 创建索引（如果不存在）
                session.run("CREATE INDEX IF NOT EXISTS FOR (p:Paper) ON (p.id)")
            return "CitationGraph: CITES index ready."
        except Exception as exc:
            return f"CitationGraph ensure error: {exc}"

    def add_citation(self, source_id: str, target_id: str, context: str = "") -> str:
        """添加一条引用关系。"""
        if not self.is_connected:
            return "CitationGraph: not connected"
        try:
            with self._gs._driver.session() as session:
                session.run(
                    """
                    MERGE (s:Paper {id: $source})
                    MERGE (t:Paper {id: $target})
                    MERGE (s)-[r:CITES]->(t)
                    SET r.context = $context
                    """,
                    source=source_id,
                    target=target_id,
                    context=context,
                )
            return f"CitationGraph: {source_id} → CITES → {target_id}"
        except Exception as exc:
            return f"CitationGraph add_citation error: {exc}"

    def get_cited_by(self, paper_id: str, limit: int = 10) -> dict[str, Any]:
        """获取引用了该论文的其他论文。"""
        if not self.is_connected:
            return {"error": "not connected"}
        try:
            with self._gs._driver.session() as session:
                query = """
                MATCH (citing:Paper)-[:CITES]->(cited:Paper {id: $paper_id})
                RETURN citing.id AS id
                LIMIT $limit
                """
                results = [rec["id"] for rec in session.run(query, paper_id=paper_id, limit=limit)]
                return {"paper_id": paper_id, "cited_by": results, "count": len(results)}
        except Exception as exc:
            return {"error": str(exc)}

    def get_citations(self, paper_id: str, limit: int = 10) -> dict[str, Any]:
        """获取该论文引用了哪些其他论文。"""
        if not self.is_connected:
            return {"error": "not connected"}
        try:
            with self._gs._driver.session() as session:
                query = """
                MATCH (source:Paper {id: $paper_id})-[:CITES]->(target:Paper)
                RETURN target.id AS id
                LIMIT $limit
                """
                results = [rec["id"] for rec in session.run(query, paper_id=paper_id, limit=limit)]
                return {"paper_id": paper_id, "citations": results, "count": len(results)}
        except Exception as exc:
            return {"error": str(exc)}

    def find_related_work(self, paper_id: str, method: str = "cocitation", limit: int = 10) -> dict[str, Any]:
        """
        寻找 Related Work：基于共引或文献耦合。

        method='cocitation': 与 paper_id 被同一篇论文引用的其他论文
        method='bibliographic_coupling': 与 paper_id 引用相同论文的其他论文
        """
        if not self.is_connected:
            return {"error": "not connected"}
        try:
            with self._gs._driver.session() as session:
                if method == "cocitation":
                    query = """
                    MATCH (p1:Paper {id: $paper_id})<-[:CITES]-(citing:Paper)-[:CITES]->(p2:Paper)
                    WHERE p2.id <> $paper_id
                    RETURN p2.id AS id, count(citing) AS shared
                    ORDER BY shared DESC
                    LIMIT $limit
                    """
                else:
                    query = """
                    MATCH (p1:Paper {id: $paper_id})-[:CITES]->(cited:Paper)<-[:CITES]-(p2:Paper)
                    WHERE p2.id <> $paper_id
                    RETURN p2.id AS id, count(cited) AS shared
                    ORDER BY shared DESC
                    LIMIT $limit
                    """
                results = [{"paper_id": rec["id"], "shared_refs": rec["shared"]} for rec in session.run(query, paper_id=paper_id, limit=limit)]
                return {"paper_id": paper_id, "method": method, "related": results}
        except Exception as exc:
            return {"error": str(exc)}
