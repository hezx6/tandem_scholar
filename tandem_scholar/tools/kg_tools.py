"""
KG Tools — GraphRAG + 独立检索工具集

工具分类：
  ┌─ 图谱工具（结构化知识，不触发向量 RAG）
  │   search_entity       → 实体寻址
  │   explore_relation    → 关系推理
  │   get_paper_subgraph  → 单篇综述
  │
  ├─ 独立检索工具（Agent 按需选用）
  │   vector_search       → 纯语义检索
  │   bm25_search         → 纯关键词检索
  │   hybrid_search       → BM25+向量融合（α 可配）
  │
  └─ 上下文限定检索
      retrieve_chunks     → KG 锁定 paper_ids → 向量取原文

Design principle: "自由选择，无需分层"
Agent 根据意图自主选择检索方式，不再硬编码降级链路。
"""

from __future__ import annotations

import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

from tandem_scholar.config import KG_MAX_HOPS, KG_MAX_NODES, MAX_TOOL_OUTPUT
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.memory.forms.flat_memory import VectorStore
from tandem_scholar.memory.forms.planar_memory import GraphStore

# Eager-initialized singletons (loaded once at startup, not on first tool call)
_gs: GraphStore | None = None
_vs: VectorStore | None = None

# arXiv API
_ARXIV_API_BASE = "http://export.arxiv.org/api/query"
_ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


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
# 辅助：解析 paper_ids 参数（兼容 JSON 数组 / 逗号分隔 / None）
# ---------------------------------------------------------------------------
def _parse_paper_ids(paper_ids: str | None) -> list[str] | None:
    """解析 paper_ids 字符串为列表，None 表示不限论文。"""
    if not paper_ids or not paper_ids.strip():
        return None
    s = paper_ids.strip()
    if s.startswith("["):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return [p.strip() for p in s.strip("[]").split(",") if p.strip()]
    return [p.strip() for p in s.split(",") if p.strip()]


# ---------------------------------------------------------------------------
# 辅助：格式化 chunks 输出
# ---------------------------------------------------------------------------
def _format_chunks(result: dict, query: str, method: str) -> str:
    """将 VectorStore.search() 结果格式化为可读文本。"""
    if "error" in result:
        return f"{method} error: {result['error']}"

    chunks = result.get("chunks", [])
    if not chunks:
        hint = result.get("hint", f"No matching chunks found.")
        return f"{method}: {hint}"

    method_label = {"vector_only": "🔬 Vector Search", "bm25_only": "🔑 BM25 Search"}.get(method, f"🔀 Hybrid Search")
    lines = [
        f'{method_label}: "{query}"',
        f"   Source papers: {', '.join(result.get('source_papers', ['(all)']))}",
        f"   Found: {len(chunks)} chunk(s)\n",
    ]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"### Chunk {i} (paper: {chunk['paper_id']}, score: {chunk['score']})")
        lines.append(chunk["text"])
        lines.append("")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


# ---------------------------------------------------------------------------
# 工具: 图谱工具（不变）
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
# 新工具: vector_search — 纯向量语义检索
# ---------------------------------------------------------------------------
def _vector_search(
    query: str,
    top_k: int = 3,
    paper_ids: str | None = None,
) -> str:
    """
    Pure vector semantic search (BGE embeddings). No BM25 involved.

    Unlike retrieve_chunks, this does NOT require paper_ids.
    Use for: open-ended semantic exploration of the paper corpus.
    """
    vs = _get_vs()
    where = {"paper_id": {"$in": ids}} if (ids := _parse_paper_ids(paper_ids)) else None
    result = vs.search(query, top_k=top_k, where=where, hybrid=False)
    return _format_chunks(result, query, "vector_only")


# ---------------------------------------------------------------------------
# 新工具: bm25_search — 纯 BM25 关键词检索
# ---------------------------------------------------------------------------
def _bm25_search(
    query: str,
    top_k: int = 3,
    paper_ids: str | None = None,
) -> str:
    """
    Pure BM25 keyword search. No vector embeddings involved.

    Excels at: exact name matching, abbreviations, formula references.
    Use for: finding papers mentioning specific model names, datasets, metrics.
    """
    vs = _get_vs()
    where = {"paper_id": {"$in": ids}} if (ids := _parse_paper_ids(paper_ids)) else None
    # BM25 纯模式: hybrid=True, alpha=1.0
    result = vs.search(query, top_k=top_k, where=where, hybrid=True, alpha=1.0)
    return _format_chunks(result, query, "bm25_only")


# ---------------------------------------------------------------------------
# 新工具: hybrid_search — BM25+向量融合（α 可配）
# ---------------------------------------------------------------------------
def _hybrid_search(
    query: str,
    top_k: int = 3,
    alpha: float = 0.5,
    paper_ids: str | None = None,
) -> str:
    """
    BM25 + Vector hybrid search with configurable alpha ratio.

    alpha = 0.0  → pure vector (semantic)
    alpha = 0.5  → balanced (default)
    alpha = 1.0  → pure BM25 (keyword)

    RRF (Reciprocal Rank Fusion) is used to merge results.
    Use for: general-purpose retrieval where both semantics and keywords matter.
    """
    vs = _get_vs()
    where = {"paper_id": {"$in": ids}} if (ids := _parse_paper_ids(paper_ids)) else None
    result = vs.search(query, top_k=top_k, where=where, hybrid=True, alpha=alpha)
    method = f"hybrid(α={alpha:.2f})"
    return _format_chunks(result, query, method)


# ---------------------------------------------------------------------------
# 新工具: web_search — 外部学术 API 搜索
# ---------------------------------------------------------------------------


def _web_search(query: str, max_results: int = 10) -> str:
    """
    Search external academic databases. Currently supports arXiv.

    Use when local corpus (KG + Vector DB) has no relevant results,
    or for discovering new papers not yet indexed.
    """
    max_results = min(max_results, 20)

    params = urllib.parse.urlencode(
        {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"{_ARXIV_API_BASE}?{params}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TandemScholar/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as exc:
        return f"web_search error: arXiv API request failed: {exc}"

    root = ET.fromstring(raw)
    papers = []
    for entry in root.findall("atom:entry", _ARXIV_NS):
        arxiv_id = entry.find("atom:id", _ARXIV_NS).text.split("/abs/")[-1]
        title = " ".join((entry.find("atom:title", _ARXIV_NS).text or "").split())
        abstract = " ".join((entry.find("atom:summary", _ARXIV_NS).text or "").split())
        published = entry.find("atom:published", _ARXIV_NS).text[:10] if entry.find("atom:published", _ARXIV_NS) is not None else ""
        authors = [a.find("atom:name", _ARXIV_NS).text for a in entry.findall("atom:author", _ARXIV_NS)]
        papers.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "authors": authors,
                "published": published,
                "abstract": abstract[:1000],
            }
        )

    if not papers:
        return f"web_search: No results found on arXiv for: {query}"

    lines = [f"🌐 Web search (arXiv): {query} ({len(papers)} found)", ""]
    for i, p in enumerate(papers, 1):
        authors_short = ", ".join(p["authors"][:3])
        if len(p["authors"]) > 3:
            authors_short += " et al."
        lines.append(f"[{i}] {p['title']}")
        lines.append(f"    arxiv:{p['arxiv_id']} | {p['published']} | {authors_short}")
        lines.append(f"    {p['abstract'][:300]}..." if len(p.get("abstract", "")) > 300 else f"    {p['abstract']}")
        lines.append("")
    return "\n".join(lines)[:MAX_TOOL_OUTPUT]


# ---------------------------------------------------------------------------
# Tool Registry factory
# ---------------------------------------------------------------------------
def create_kg_tools() -> ToolRegistry:
    """
    Build a ToolRegistry with all retrieval tools.

    Includes: 3 KG tools + 4 independent search tools + 1 context-limited tool.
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

    # ------------------------------------------------------------------
    # 独立检索工具
    # ------------------------------------------------------------------

    registry.register(
        name="vector_search",
        description=(
            "Pure vector semantic search (BGE embeddings). "
            "Returns text chunks ranked by cosine similarity to the query. "
            "Use for: open-ended semantic exploration when you DON'T have paper_ids yet. "
            "Unlike retrieve_chunks, this does NOT require paper_ids — searches the whole corpus. "
            "Use for: 'Find papers about speculative decoding' / 'What methods relate to KV-cache?'"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max chunks to return (default 3, max 5)",
                },
                "paper_ids": {
                    "type": "string",
                    "description": "Optional: comma-separated or JSON array to filter (e.g. 'id1,id2' or '[\"id1\"]')",
                },
            },
            "required": ["query"],
        },
        handler=_vector_search,
    )

    registry.register(
        name="bm25_search",
        description=(
            "Pure BM25 keyword search. No vector embeddings involved. "
            "Excels at: exact name matching, abbreviations, formula/model references. "
            "Use when you need precise keyword hits (e.g., 'KV-cache', '3.2× throughput', 'LoRA'). "
            "Use for: 'Papers that mention FlashAttention-2' / 'Exact name lookup'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword query (uses word-level token matching)",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max chunks to return (default 3, max 5)",
                },
                "paper_ids": {
                    "type": "string",
                    "description": "Optional: comma-separated or JSON array to filter",
                },
            },
            "required": ["query"],
        },
        handler=_bm25_search,
    )

    registry.register(
        name="hybrid_search",
        description=(
            "BM25 + Vector hybrid search with configurable alpha ratio. "
            "alpha=0.0 → pure vector (semantic), alpha=0.5 → balanced, alpha=1.0 → pure BM25. "
            "Uses RRF (Reciprocal Rank Fusion) to merge both result sets. "
            "Best for: general-purpose academic search where both semantics and keywords matter."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language query",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max chunks to return (default 3, max 5)",
                },
                "alpha": {
                    "type": "number",
                    "description": "BM25 weight: 0.0=pure vector, 0.5=balanced, 1.0=pure BM25",
                },
                "paper_ids": {
                    "type": "string",
                    "description": "Optional: comma-separated or JSON array to filter",
                },
            },
            "required": ["query"],
        },
        handler=_hybrid_search,
    )

    registry.register(
        name="web_search",
        description=(
            "Search external academic databases (arXiv) for papers. "
            "Use when local corpus (KG + Vector DB) has no relevant results, "
            "or for discovering NEW papers not yet indexed in the local database. "
            "Returns titles, authors, abstracts, and arXiv IDs. "
            "Use for: 'Find recent papers on speculative decoding' / 'Search arXiv for X'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (sent to arXiv API)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results (default 10, max 20)",
                },
            },
            "required": ["query"],
        },
        handler=_web_search,
    )

    return registry
