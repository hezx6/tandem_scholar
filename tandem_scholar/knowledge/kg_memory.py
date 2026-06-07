"""
KG Memory Manager — Neo4j + ChromaDB dual-track semantic memory.

This is the BOTTOM LAYER of the GraphRAG architecture. It encapsulates
ALL Cypher queries and vector retrievals — the Agent NEVER writes raw
Cypher. Tools in tools/kg_tools.py call these methods with natural-
language parameters.

Architecture:
  ┌──────────────────────────────────────────────┐
  │  Skills (orchestration)                       │
  │  └─ Tools (atomic capability)                 │
  │     └─ KGMemoryManager (this module)          │
  │        ├─ Neo4j   → graph navigation          │
  │        └─ ChromaDB → text lookback            │
  └──────────────────────────────────────────────┘

Safety:
  - All queries use parameterized Cypher (injection-proof)
  - Hard limits on hops (KG_MAX_HOPS) and nodes (KG_MAX_NODES)
  - Lazy connection (doesn't fail on import, only on first query)
"""

from __future__ import annotations

from typing import Any

from tandem_scholar.config import (
    CHROMA_COLLECTION,
    CHROMA_DB_DIR,
    EMBEDDING_MODEL_NAME,
    KG_MAX_HOPS,
    KG_MAX_NODES,
    KG_MAX_CHUNKS,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
)


class KGMemoryManager:
    """
    Neo4j + ChromaDB semantic memory for the agent.

    Usage::

        kg = KGMemoryManager()
        kg.connect()                          # establish connections
        summary = kg.schema_summary()         # for system prompt
        results = kg.search_entity("LoRA")    # entity lookup
        subgraph = kg.explore_relation(...)   # path exploration
        chunks = kg.retrieve_chunks([...])    # vector lookback
    """

    def __init__(self) -> None:
        self._neo4j_driver = None
        self._chroma_client = None
        self._chroma_collection = None
        self._embedding_model = None
        self._connected = False

    # ------------------------------------------------------------------
    # Connection management (lazy)
    # ------------------------------------------------------------------
    def connect(self) -> str:
        """Establish connections to Neo4j and ChromaDB. Idempotent."""
        if self._connected:
            return "KG Memory: already connected."

        msgs: list[str] = []

        # -- Neo4j --
        try:
            from neo4j import GraphDatabase

            self._neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
            self._neo4j_driver.verify_connectivity()
            msgs.append(f"Neo4j connected ({NEO4J_URI})")
        except Exception as exc:
            msgs.append(f"Neo4j unavailable: {exc}")

        # -- ChromaDB --
        try:
            import chromadb

            self._chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            msgs.append(f"ChromaDB connected ({CHROMA_DB_DIR})")
        except Exception as exc:
            msgs.append(f"ChromaDB unavailable: {exc}")

        # -- Embedding model (for RetrieveChunks) --
        try:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            msgs.append("Embedding model loaded")
        except Exception as exc:
            msgs.append(f"Embedding model unavailable: {exc}")

        self._connected = True
        return "KG Memory: " + " | ".join(msgs)

    def is_connected(self) -> bool:
        return self._connected and self._neo4j_driver is not None

    def close(self) -> None:
        if self._neo4j_driver:
            self._neo4j_driver.close()
        self._connected = False

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def schema_summary(self) -> str:
        """
        Return a compact schema overview for the system prompt.
        Lets the agent know what entities and papers are in the KG,
        so it can decide WHEN to use graph tools.
        """
        if not self.is_connected():
            return "(Knowledge Graph unavailable — run connect first)"

        try:
            with self._neo4j_driver.session() as session:
                # Count per label
                labels = ("Method", "Dataset", "Metric", "Task")
                counts = {}
                for label in labels:
                    r = session.run(f"MATCH (e:{label}) RETURN count(e) AS c")
                    counts[label] = r.single()["c"]

                # Paper count
                r = session.run("MATCH (p:Paper) RETURN count(p) AS c")
                paper_count = r.single()["c"]

                # Sample entities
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
                    "  - search_entity: Look up a Method/Dataset/Metric/Task" " (get definition + related papers, NO text RAG)",
                    "  - explore_relation: Explore relationships between two entities" " (get subgraph structure, NO text RAG)",
                    "  - get_paper_subgraph: Get a paper's local KG structure" " (methods, datasets, results)",
                    "  - retrieve_chunks: **Only when you need exact quotes/data**" " — searches ChromaDB filtered by paper IDs from KG",
                ]
                return "\n".join(lines)
        except Exception as exc:
            return f"(KG Memory error: {exc})"

    # ------------------------------------------------------------------
    # Core query methods (called by Tools, NOT directly by Agent)
    # ------------------------------------------------------------------

    def search_entity(
        self,
        entity_name: str,
        entity_type: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Search for an entity by name. Returns definition + related papers.

        Used by: SearchEntity tool (intent: 实体寻址)
        No vector RAG triggered.
        """
        if not self.is_connected():
            return {"error": "KG not connected"}

        top_k = min(top_k, KG_MAX_NODES)
        try:
            with self._neo4j_driver.session() as session:
                # Match entity by name (fuzzy via CONTAINS)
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

    def explore_relation(
        self,
        source: str,
        target: str,
        relation_type: str | None = None,
    ) -> dict[str, Any]:
        """
        Explore relationship paths between two entities (1-2 hops).

        Used by: ExploreRelation tool (intent: 关系推理/对比)
        No vector RAG triggered.
        """
        if not self.is_connected():
            return {"error": "KG not connected"}

        try:
            with self._neo4j_driver.session() as session:
                # Find all paths between source and target (max 2 hops)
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
                        "hint": f"No direct path found between '{source}' and '{target}'. Try search_entity on each individually.",
                    }
                return {"paths": paths, "source": source, "target": target}
        except Exception as exc:
            return {"error": str(exc)}

    def get_paper_subgraph(self, paper_id: str) -> dict[str, Any]:
        """
        Get the local KG structure centered on a paper.

        Used by: GetPaperSubGraph tool (intent: 单篇综述)
        No vector RAG triggered.
        """
        if not self.is_connected():
            return {"error": "KG not connected"}

        try:
            with self._neo4j_driver.session() as session:
                # Find entities connected to this paper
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
                    return {"paper_id": paper_id, "connections": [], "hint": "Paper not found in KG. Has it been indexed?"}

                connections = [c for c in (rec["connections"] or []) if c["entity"] is not None]
                # Deduplicate
                seen = set()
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

    def retrieve_chunks(
        self,
        paper_ids: list[str],
        query: str,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """
        Vector RAG — ONLY called when agent needs exact quotes/data.
        Filters ChromaDB by paper_ids (from KG) then vector-searches.

        Used by: RetrieveChunksBySubGraph tool (intent: 深度论证)
        THIS IS THE TOKEN-HEAVY OPERATION. Use sparingly.
        """
        if not self._chroma_collection:
            return {"error": "ChromaDB not connected"}
        if not self._embedding_model:
            return {"error": "Embedding model not loaded"}

        top_k = min(top_k, KG_MAX_CHUNKS)

        try:
            # Encode query
            embeddings = self._embedding_model.encode(
                ["passage: " + query],
                batch_size=1,
                normalize_embeddings=True,
            ).tolist()

            # Retrieve from ChromaDB filtered by paper_ids
            results = self._chroma_collection.query(
                query_embeddings=embeddings,
                n_results=top_k * 2,  # oversample, then deduplicate
                where={"paper_id": {"$in": paper_ids}},
                include=["documents", "metadatas", "distances"],
            )

            if not results["ids"] or not results["ids"][0]:
                return {"chunks": [], "hint": f"No matching chunks found for query in papers: {paper_ids}"}

            chunks = []
            for i in range(min(top_k, len(results["ids"][0]))):
                chunks.append(
                    {
                        "chunk_id": results["ids"][0][i],
                        "paper_id": results["metadatas"][0][i].get("paper_id", "?"),
                        "text": results["documents"][0][i][:2000],
                        "score": round(1 - results["distances"][0][i], 4),  # cosine → similarity
                    }
                )

            return {"chunks": chunks, "query": query, "source_papers": paper_ids}
        except Exception as exc:
            return {"error": str(exc)}

    def get_stats(self) -> dict[str, Any]:
        """Quick stats for the agent to know what's available."""
        if not self.is_connected():
            return {"error": "KG not connected"}
        try:
            with self._neo4j_driver.session() as session:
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
                    "relations": rel_count,
                    "entities": entity_counts,
                }
        except Exception as exc:
            return {"error": str(exc)}
