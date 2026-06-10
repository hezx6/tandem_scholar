"""
KG Tools — GraphRAG atomic tools for the Agent Loop.

Four fine-grained tools that translate natural-language intents into
KG queries. The Agent NEVER writes Cypher — all queries are encapsulated
in GraphStore / VectorStore.

Tool-to-Intent mapping:
  search_entity       → 实体寻址 (概念解释, NO vector RAG)
  explore_relation    → 关系推理 (对比/溯源, NO vector RAG)
  get_paper_subgraph  → 单篇综述 (局部结构, NO vector RAG)
  retrieve_chunks     → 深度论证 (KG锁定→向量取原文, TOKEN-HEAVY)

Design principle: "摘要优先，原文兜底"
The first three tools return graph-structured summaries only.
Only retrieve_chunks triggers expensive vector RAG.
"""

from __future__ import annotations

import json

from tandem_scholar.config import KG_MAX_HOPS, KG_MAX_NODES, MAX_TOOL_OUTPUT
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.memory.forms.flat_memory import VectorStore
from tandem_scholar.memory.forms.planar_memory import GraphStore

# Eager-initialized singletons (loaded once at startup, not on first tool call)
_gs: GraphStore | None = None
_vs: VectorStore | None = None


def _init_stores() -> tuple[GraphStore, VectorStore]:
    """Initialize both graph and vector stores once at startup."""
    gs = GraphStore()
    gs.connect()
    vs = VectorStore()
    vs.connect()
    return gs, vs


def _get_gs() -> GraphStore:
    """Return the GraphStore singleton."""
    global _gs
    if _gs is None:
        _gs, _ = _init_stores()
    return _gs


def _get_vs() -> VectorStore:
    """Return the VectorStore singleton."""
    global _vs
    if _vs is None:
        _, _vs = _init_stores()
    return _vs


# ---------------------------------------------------------------------------
# Tool handlers
# ---------------------------------------------------------------------------


def _search_entity(entity_name: str, entity_type: str | None = None) -> str:
    """
    Search for an academic entity (Method, Dataset, Metric, Task).

    Intent: 实体寻址 — "What is LoRA?" "Explain BERT."
    Returns: entity definition + related papers + relationships.
    NO vector RAG triggered.
    """
    gs = _get_gs()
    result = gs.search_entity(entity_name, entity_type)

    if "error" in result:
        return f"search_entity error: {result['error']}"

    entities = result.get("entities", [])
    if not entities:
        return f"No entity found matching '{entity_name}'.\n" "Try a shorter or more general name, or use search_papers to find relevant literature first."

    lines = [f'🔍 Entity search: "{entity_name}" — {len(entities)} result(s)\n']
    for i, ent in enumerate(entities, 1):
        lines.append(f"## {i}. {ent['name']} [{ent['type']}]")
        lines.append(f"   {ent['summary']}")
        lines.append(f"   Related papers: {', '.join(ent['paper_ids'][:5]) if ent['paper_ids'] else '(none)'}")

        if ent["relations"]:
            lines.append("   Relationships:")
            for rel in ent["relations"][:8]:
                desc = f" — {rel['desc']}" if rel.get("desc") else ""
                lines.append(f"     • [{rel['type']}] → {rel['target']}{desc}")
        lines.append("")

    lines.append("---\n" "*💡 Need exact data or quotes? Use `retrieve_chunks` with the" " paper_ids listed above to pull original text from the vector DB.*")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


def _explore_relation(
    source_entity: str,
    target_entity: str,
    relation_type: str | None = None,
) -> str:
    """
    Explore relationship paths between two entities.

    Intent: 关系推理/对比 — "Compare LoRA and Full Fine-tuning."
    Returns: subgraph paths with relationship descriptions.
    NO vector RAG triggered.
    """
    gs = _get_gs()
    result = gs.explore_relation(source_entity, target_entity, relation_type)

    if "error" in result:
        return f"explore_relation error: {result['error']}"

    paths = result.get("paths", [])
    if not paths:
        hint = result.get("hint", "")
        return f"🔗 No relationship path found between '{source_entity}' and '{target_entity}'.\n{hint}"

    lines = [
        f'🔗 Relationship: "{source_entity}" ↔ "{target_entity}"',
        f"   Found {len(paths)} path(s) (max {KG_MAX_HOPS} hops):\n",
    ]
    for pi, path in enumerate(paths, 1):
        nodes = path["nodes"]
        edges = path["edges"]
        # Build a readable path description
        node_names = [n["name"] for n in nodes]
        path_str = " → ".join(node_names)
        lines.append(f"### Path {pi}: {path_str}")

        for j, edge in enumerate(edges):
            desc = edge.get("description", "")
            desc_str = f": {desc}" if desc else ""
            lines.append(f"    [{edge['type']}]{desc_str}")

        # Node summaries
        for node in nodes:
            if node.get("summary"):
                lines.append(f"    📌 {node['name']}: {node['summary'][:200]}")

        lines.append("")

    lines.append("---\n" "*💡 Need exact quantitative comparisons or data? " "Use `retrieve_chunks` with the paper IDs from `search_entity` " "to pull original experimental results.*")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


def _get_paper_subgraph(paper_id: str) -> str:
    """
    Get the local KG structure for a specific paper.

    Intent: 单篇综述 — "Summarize the methods in paper X."
    Returns: methods, datasets, metrics used in the paper.
    NO vector RAG triggered.
    """
    gs = _get_gs()
    result = gs.get_paper_subgraph(paper_id)

    if "error" in result:
        return f"get_paper_subgraph error: {result['error']}"

    connections = result.get("connections", [])
    if not connections:
        hint = result.get("hint", "Paper may not have been indexed in the KG yet.")
        return f"📄 Paper: {paper_id}\n{hint}"

    lines = [
        f"📄 Paper: {paper_id}",
        f"   Indexed chunks: {result.get('chunk_count', 0)}",
        f"   KG connections: {len(connections)}\n",
    ]

    # Group by entity
    entities: dict[str, list] = {}
    for conn in connections:
        ent = conn["entity"]
        if ent not in entities:
            entities[ent] = []
        entities[ent].append(conn)

    for ent_name, conns in entities.items():
        etype = conns[0].get("type", "?")
        summary = conns[0].get("summary", "")
        lines.append(f"### {ent_name} [{etype}]")
        if summary:
            lines.append(f"    {summary[:300]}")
        for c in conns:
            rel = c.get("relation", {})
            if rel.get("target"):
                desc = f" — {rel['desc'][:200]}" if rel.get("desc") else ""
                lines.append(f"    • [{rel.get('type', '?')}] → {rel['target']}{desc}")
        lines.append("")

    lines.append("---\n" "*💡 To read the actual paper text on a specific topic, " "use `retrieve_chunks` with paper_id and a focused query.*")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


def _retrieve_chunks(
    paper_ids: str,  # JSON string or comma-separated
    query: str,
    top_k: int = 3,
) -> str:
    """
    Vector RAG triggered ONLY after KG has narrowed down relevant papers.

    Intent: 深度论证 — "Show me the exact experimental data for LoRA on GLUE."
    This IS the token-heavy operation. Use only when the agent needs
    precise quotes, numbers, or detailed evidence.

    Parameters
    ----------
    paper_ids : str
        JSON array string (e.g. '["paper1","paper2"]') or comma-separated.
    query : str
        Natural language query for what text chunk to find.
    top_k : int
        Max chunks to return (default 3, hard limit KG_MAX_CHUNKS).
    """
    # Parse paper_ids (accept JSON array string or comma-separated)
    if paper_ids.strip().startswith("["):
        try:
            ids = json.loads(paper_ids)
        except json.JSONDecodeError:
            ids = [p.strip() for p in paper_ids.strip("[]").split(",") if p.strip()]
    else:
        ids = [p.strip() for p in paper_ids.split(",") if p.strip()]

    if not ids:
        return "retrieve_chunks error: No paper_ids provided. Use search_entity or get_paper_subgraph first to find relevant paper IDs."

    vs = _get_vs()
    result = vs.search(query, top_k, where={"paper_id": {"$in": ids}})

    if "error" in result:
        return f"retrieve_chunks error: {result['error']}"

    chunks = result.get("chunks", [])
    if not chunks:
        hint = result.get("hint", f"No matching chunks in papers: {ids}")
        return hint

    lines = [
        f'📎 Chunk retrieval: "{query}"',
        f"   Source papers: {', '.join(result.get('source_papers', ids))}",
        f"   Found: {len(chunks)} chunk(s)\n",
    ]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"### Chunk {i} (paper: {chunk['paper_id']}, score: {chunk['score']})")
        lines.append(chunk["text"])
        lines.append("")

    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


# ---------------------------------------------------------------------------
# Tool Registry factory
# ---------------------------------------------------------------------------
def create_kg_tools() -> ToolRegistry:
    """
    Build a ToolRegistry with the four GraphRAG tools.

    These should be merged into the main ToolRegistry in main.py / ui/app.py.
    """
    # Eager init: load stores at startup, not on first tool call
    global _gs, _vs
    if _gs is None or _vs is None:
        _gs, _vs = _init_stores()

    registry = ToolRegistry()

    registry.register(
        name="search_entity",
        description=(
            "Search the Knowledge Graph for an academic entity (Method, Dataset, Metric, Task). "
            "Returns entity definition, summary, and related papers. "
            "Use for: 'What is X?' / 'Explain method Y'. "
            "NO vector RAG triggered — only structured graph data returned."
        ),
        parameters={
            "type": "object",
            "properties": {
                "entity_name": {
                    "type": "string",
                    "description": "Entity name to search (e.g., 'LoRA', 'GLUE', 'BERT')",
                },
                "entity_type": {
                    "type": "string",
                    "enum": ["Method", "Dataset", "Metric", "Task"],
                    "description": "Optional entity type filter",
                },
            },
            "required": ["entity_name"],
        },
        handler=_search_entity,
    )

    registry.register(
        name="explore_relation",
        description=(
            "Explore relationship paths between two entities in the Knowledge Graph. " "Returns subgraph paths with relationship descriptions. " "Use for: 'Compare A and B' / 'How does X relate to Y?'. " "NO vector RAG triggered."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source_entity": {
                    "type": "string",
                    "description": "Source entity name",
                },
                "target_entity": {
                    "type": "string",
                    "description": "Target entity name",
                },
                "relation_type": {
                    "type": "string",
                    "enum": ["PROPOSES", "USES", "EVALUATED_ON", "OUTPERFORMS", "EXTENDS", "COMPARED_WITH"],
                    "description": "Optional filter by relationship type",
                },
            },
            "required": ["source_entity", "target_entity"],
        },
        handler=_explore_relation,
    )

    registry.register(
        name="get_paper_subgraph",
        description=(
            "Get the local Knowledge Graph structure for a specific paper. "
            "Returns methods, datasets, and metrics used in the paper. "
            "Use for: 'What methods does paper X use?' / 'Summarize paper Y'. "
            "NO vector RAG triggered."
        ),
        parameters={
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "string",
                    "description": "Paper identifier (arXiv ID or internal ID from the KG)",
                },
            },
            "required": ["paper_id"],
        },
        handler=_get_paper_subgraph,
    )

    registry.register(
        name="retrieve_chunks",
        description=(
            "⚠️ TOKEN-HEAVY: Retrieve original text chunks from the vector DB, "
            "filtered to specific papers identified by the Knowledge Graph. "
            "ONLY use when you need exact quotes, numerical data, or detailed "
            "evidence that the graph summaries don't provide. "
            "Use AFTER search_entity/get_paper_subgraph to get paper_ids. "
            "Use for: 'Show the exact experimental results' / 'Quote the original text'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "paper_ids": {
                    "type": "string",
                    "description": ("Comma-separated paper IDs or JSON array string, " "obtained from search_entity or get_paper_subgraph. " 'E.g., "paper1,paper2" or \'["paper1","paper2"]\''),
                },
                "query": {
                    "type": "string",
                    "description": "Natural language query for the text chunk to find",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max chunks to return (default 3)",
                },
            },
            "required": ["paper_ids", "query"],
        },
        handler=_retrieve_chunks,
    )

    return registry
