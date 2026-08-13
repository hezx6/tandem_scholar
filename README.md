<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Tandem_Scholar-%F0%9F%8E%93-4FC3F7?style=for-the-badge&logo=readthedocs&logoColor=white&labelColor=1a1a2e">
    <img alt="Tandem Scholar" src="https://img.shields.io/badge/Tandem_Scholar-%F0%9F%8E%93-4FC3F7?style=for-the-badge&logo=readthedocs&logoColor=white&labelColor=1a1a2e" width="420">
  </picture>
</p>

<p align="center">
  <em>AI-powered academic paper writing assistant — draft, research, revise, and polish scholarly manuscripts.</em>
</p>

<p align="center">
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python version">
  </a>
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License">
  </a>
  <a href="">
    <img src="https://img.shields.io/badge/Neo4j-Knowledge%20Graph-008CC1?logo=neo4j&logoColor=white" alt="Neo4j">
  </a>
  <a href="">
    <img src="https://img.shields.io/badge/ChromaDB-Vector%20Store-336791" alt="ChromaDB">
  </a>
  <a href="">
    <img src="https://img.shields.io/badge/BM25%2BBGE-Hybrid%20RAG-FF6F00" alt="Hybrid RAG">
  </a>
  <a href="">
    <img src="https://img.shields.io/badge/Chainlit-UI-7B68EE" alt="Chainlit">
  </a>
</p>

---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Features](#-features)
- [Architecture](#-architecture)
- [GraphRAG System](#-graphrag-system)
- [Hybrid Search (BM25 + Embedding)](#-hybrid-search-bm25--embedding)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [Skills & Workflows](#-skills--workflows)
- [License](#-license)

---

## 🚀 Quick Start

### Installation

```bash
# 1. Clone & enter
git clone <repo> && cd tandem-scholar

# 2. Install dependencies
uv sync

# 3. Configure environment
cp .env.example .env   # Edit with your API keys
```

### Starting Dependencies

```bash
# 4. Start Neo4j (knowledge graph database)
docker start neo4j

# 5. (Optional) Start local LLM server for KG extraction
docker start freellmapi-freellmapi-1
```

> 如果容器还不存在，首次创建：
> ```bash
> # Remove any existing container first
> sudo docker rm -f neo4j
>
> # Password 自动从 .env 中读取
> sudo docker run -d --name neo4j \
>   -p 7474:7474 -p 7687:7687 \
>   -e NEO4J_AUTH=neo4j/$(grep NEO4J_PASSWORD .env | cut -d= -f2) \
>   -v /home/hzx/neo4j_data:/data \
>   neo4j:5
> ```

### Launch Web UI

```bash
# 6. Start the Chainlit web interface
python main.py
```

The web UI will be available at `http://localhost:8000` by default.

### Building the GraphRAG Index

Before using KG-powered features, build the vector database and knowledge graph from your paper collection:

```bash
# 5. Place your PDFs in the input directory
cp /path/to/papers/*.pdf paper_kg/paper_pdf/

# 6. Parse PDFs → Markdown (using MinerU)
mineru -p paper_kg/paper_pdf/ -o paper_kg/paper_md/

# 7. Build ChromaDB vector store + Neo4j knowledge graph
python paper_kg/build_kg_vec_offline.py
```

> The build script handles: text chunking (500-word sliding window), BGE embedding → ChromaDB, LLM-based entity/relation extraction → Neo4j.

### Prerequisites

- Python 3.11+
- Neo4j database (for Knowledge Graph)
- Local LLM server (optional, for KG extraction)
- API key for cloud LLM (OpenAI-compatible)

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🧠 **Agent Loop**
OpenAI-compatible agent loop with tool-use orchestration, permission hooks, error recovery, and context compaction.

</td>
<td width="50%">

### 🗃️ **Hybrid GraphRAG**
Dual-track memory: **Neo4j** knowledge graph + **ChromaDB** vector store, connected by chunk-level anchors.

</td>
</tr>
<tr>
<td width="50%">

### 🔀 **BM25 + Embedding Search**
Hybrid retrieval with configurable α-ratio between BM25 keyword matching and BGE semantic embeddings, fused via RRF.

</td>
<td width="50%">

### 📝 **LaTeX Integration**
Full pdflatex→bibtex→pdflatex×2 compilation chain with automatic error/warning extraction from `.log` files.

</td>
</tr>
<tr>
<td width="50%">

### 🤖 **Multi-Agent Collaboration**
Persistent teammates with inbox messaging, plan approval protocols, and git worktree isolation per task.

</td>
<td width="50%">

### 📚 **Paper Pipeline**
End-to-end: PDF → MinerU parsing → chunking → vector indexing → LLM-based KG entity/relation extraction.

</td>
</tr>
<tr>
<td width="50%">

### 🎯 **Intent-Driven Retrieval**
Four atomic GraphRAG tools map to writing intents — entity lookup, relation comparison, paper summary, evidence retrieval.

</td>
<td width="50%">

### 🧩 **Skill System**
On-demand domain knowledge injection (draft lit review, find research gap, targeted editing, LaTeX best practices).

</td>
</tr>
</table>

---

## 🏗 Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              Chainlit Web UI                                 │
│                              (tandem_scholar/ui/app.py)                      │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Agent Loop (core/agent_loop.py) — OpenAI-compatible API                    │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │  ToolRegistry (core/tool_dispatch.py)                                │   │
│   │  ┌──────────────┐ ┌────────────────┐ ┌──────────────┐              │   │
│   │  │ Base Tools   │ │ Academic Tools │ │ KG Tools     │              │   │
│   │  │ • bash       │ │ • search_papers│ │ • search_entity             │   │
│   │  │ • read_file  │ │ • compile_latex│ │ • explore_relation          │   │
│   │  │ • write_file │ │ • get_paper    │ │ • get_paper_subgraph        │   │
│   │  │ • edit_file  │ │                │ │ • retrieve_chunks           │   │
│   │  └──────────────┘ └────────────────┘ └──────────────┘              │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│   Memory System (tandem_scholar/memory/)                                     │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │  ┌─ forms/ ────────────────────────┐  ┌─ dynamics/ ──────────────┐  │   │
│   │  │  VectorStore (ChromaDB + BGE)   │  │  RetrievalEngine         │  │   │
│   │  │  GraphStore  (Neo4j)            │  │   3-layer fallback       │  │   │
│   │  │  HierarchicalSummary            │  │   + LLM rerank           │  │   │
│   │  └─────────────────────────────────┘  │   + BM25 Hybrid          │  │   │
│   │                                       └──────────────────────────┘  │   │
│   │  ┌─ functions/ ──────────────────────────────────────────────────┐  │   │
│   │  │  FactualMemory | ExperientialMemory | WorkingMemory          │  │   │
│   │  │  ManuscriptMemory (tex/bib structural cache)                 │  │   │
│   │  └──────────────────────────────────────────────────────────────┘  │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│   Core Services                                                              │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │  ContextCompact  ←  ErrorRecovery  ←  ModelRouter                    │   │
│   │  Permissions     ←  Background     ←  Cron  ←  Hooks                │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│   Collaboration                                                              │
│   ┌──────────────────────────────────────────────────────────────────────┐   │
│   │  Subagent  →  Team  →  MessageBus  →  Protocols  →  Worktree        │   │
│   └──────────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 🗄 GraphRAG System

### Retrieval: Intent → Strategy → Tool

```mermaid
graph LR
    A[Writing Intent] --> B{Which layer?}
    B -->|Concept lookup| C[KG Entity]
    B -->|Method comparison| D[KG Relation]
    B -->|Paper summary| E[Paper Subgraph]
    B -->|Need quotes/data| F[Vector RAG]
    C --> G[search_entity]
    D --> H[explore_relation]
    E --> I[get_paper_subgraph]
    F --> J[retrieve_chunks]
```

| Intent | Strategy | Tool | Vector RAG? |
|--------|----------|------|:-----------:|
| Explain a concept/method | Entity lookup → KG | `search_entity` | ❌ |
| Compare two methods | Relation traversal | `explore_relation` | ❌ |
| Summarize a single paper | Local KG structure | `get_paper_subgraph` | ❌ |
| Need exact quote / data | KG → paper IDs → vector | `retrieve_chunks` | ✅ |

> **Principle:** *Structure first, evidence on demand.* KG tools return structured summaries. Vector RAG (token-heavy) triggers only when precise evidence is needed.

### Ingestion Pipeline

```
PDF Papers
    │
    ├─ MinerU CLI ──▶ Markdown
    │
    ├─ Chunking (500-word sliding window, 50-word overlap)
    │     │
    │     ├─▶ ChromaDB (BGE large-en-v1.5 embeddings, cosine distance)
    │     └─▶ Neo4j Paper node (stores chunk_ids as anchor)
    │
    └─ LLM Extraction (temperature=0.1, json_object)
          │
          ├─ Entities: Method / Dataset / Metric / Task
          └─ Relations: PROPOSES / USES / EVALUATED_ON /
                        OUTPERFORMS / EXTENDS / COMPARED_WITH
```

---

## 🔀 Hybrid Search (BM25 + Embedding)

The vector store supports **configurable BM25 + embedding hybrid search** with Reciprocal Rank Fusion (RRF).

```
User Query
    │
    ├─► Vector Search (BGE large-en-v1.5) ── semantic matching
    │
    ├─► BM25 Search (BM25Okapi) ──────────── keyword matching
    │
    └─► RRF Fusion ───────────────────────── score = α·BM25 + (1-α)·Vec + RRF_bonus
         │                                     where RRF = 1/(rank + 60)
         └─► Final ranked results
```

**Configuration** (via environment variables):

| Variable | Default | Description |
|----------|---------|-------------|
| `BM25_ENABLED` | `true` | Enable hybrid search |
| `BM25_ALPHA` | `0.5` | BM25 weight (0 = pure vector, 1 = pure BM25) |
| `BM25_K1` | `1.5` | BM25 term frequency saturation |
| `BM25_B` | `0.75` | BM25 document length normalization |

**Recommended α values:**

| Scenario | α | Rationale |
|:--------:|:--:|-----------|
| General academic search | 0.5 | Balanced semantic + keyword |
| Known named concepts | 0.7 | Emphasize exact names (LoRA, KV-cache) |
| Fuzzy / analogy queries | 0.3 | Emphasize semantic understanding |
| Precise experimental data | 0.8 | Exact model names, datasets, numbers |

---

## 📁 Project Structure

<details>
<summary>Click to expand full project tree</summary>

```
tandem-scholar/
├── main.py                          # Chainlit launcher
├── chainlit.md                      # Welcome page
├── pyproject.toml                   # Dependencies
├── .env                             # Configuration (gitignored)
│
├── tandem_scholar/                  # Main package
│   ├── config.py                    # Paths, models, thresholds
│   ├── core/
│   │   ├── agent_loop.py            # Tool-use loop (OpenAI-compatible)
│   │   ├── tool_dispatch.py         # ToolRegistry
│   │   ├── context_compact.py       # 3-layer compaction
│   │   ├── error_recovery.py        # 429/529 retry + fallback
│   │   ├── model_router.py          # Cloud ↔ Local routing
│   │   ├── permissions.py           # Pre/Post-ToolUse hooks
│   │   ├── cron.py                  # 5-field scheduler
│   │   ├── background.py            # Threaded bg execution
│   │   ├── skill_loader.py          # YAML skill parser
│   │   └── hooks.py                 # Observability
│   ├── memory/
│   │   ├── forms/
│   │   │   ├── flat_memory.py       # VectorStore (ChromaDB + BGE + BM25)
│   │   │   ├── planar_memory.py     # GraphStore + CitationGraph (Neo4j)
│   │   │   └── hierarchical.py      # LLM paper summaries
│   │   ├── functions/
│   │   │   ├── factual.py           # Unified vector+graph+summary
│   │   │   ├── experiential.py      # Cases + strategies
│   │   │   ├── working.py           # Editing context
│   │   │   └── manuscript_memory.py # .tex/.bib structure cache
│   │   └── dynamics/
│   │       ├── formation.py         # Paper→KG extraction
│   │       ├── evolution.py         # Dedup, stale, forget
│   │       └── retrieval.py         # 3-layer + LLM rerank
│   ├── planning/
│   │   ├── todo.py                  # In-conversation todos
│   │   └── task_system.py           # Persistent paper tasks
│   ├── collaboration/
│   │   ├── message_bus.py           # JSONL inbox messaging
│   │   ├── subagent.py              # Child agent isolation
│   │   ├── team.py                  # Teammate lifecycle
│   │   ├── protocols.py             # Plan approval handshake
│   │   └── worktree.py              # Git worktree isolation
│   ├── plugins/
│   │   └── mcp.py                   # MCP server integration
│   ├── tools/
│   │   ├── base_tools.py            # bash, read, write, edit
│   │   ├── academic_tools.py        # arXiv, LaTeX compilation
│   │   └── kg_tools.py              # GraphRAG atomic tools
│   └── ui/
│       └── app.py                   # Chainlit web interface
│
├── paper_kg/                        # Offline GraphRAG build
│   ├── build_kg_vec_offline.py      # Build pipeline
│   ├── paper_pdf/                   # PDF sources (gitignored)
│   ├── paper_md/                    # MinerU output (gitignored)
│   ├── chroma_db/                   # Vector DB (gitignored)
│   └── Models/                      # BGE embeddings (gitignored)
│
├── skills/                          # Domain skills (on-demand)
│   ├── draft-lit-review/
│   ├── find-research-gap/
│   ├── search-paper/
│   ├── targeted-editing/
│   ├── paper-structure/
│   ├── latex-writing/
│   └── literature-review/
│
├── manuscript/                      # LaTeX paper project
│   ├── manuscript.tex
│   ├── ref.bib
│   ├── IEEEtran.cls
│   └── IEEEtran.bst
│
└── tests/
```
</details>

---

## ⚙️ Configuration

Key environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `CLOUD_BASE_URL` | — | OpenAI-compatible API endpoint |
| `CLOUD_API_KEY` | — | API key for cloud LLM |
| `CLOUD_MODEL` | — | Cloud model name |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection |
| `NEO4J_PASSWORD` | — | Neo4j password |
| `BM25_ALPHA` | `0.5` | Hybrid search ratio |
| `EMBEDDING_MODEL` | `bge-large-en-v1.5` | Local embedding model path |
| `ZOTERO_API_KEY` | — | Zotero API key (enables read-only Zotero MCP) |
| `ZOTERO_LIBRARY_ID` | — | Zotero library ID (your User ID) |
| `ZOTERO_LIBRARY_TYPE` | `user` | Library type: `user` or `group` |

See `tandem_scholar/config.py` for all available options.

### 🔌 Zotero MCP Integration

Tandem Scholar connects to your Zotero library through the **Model Context
Protocol** via [`zotero-mcp`](https://github.com/kujenga/zotero-mcp) — a
read-only MCP server spawned as a `uvx` stdio subprocess.

**1. Get your Zotero credentials** at <https://www.zotero.org/settings/keys>:

- `ZOTERO_API_KEY` — create an API key
- `ZOTERO_LIBRARY_ID` — your User ID (library ID)

**2. Fill in `.env`:**

```bash
ZOTERO_API_KEY=your_api_key
ZOTERO_LIBRARY_ID=1234567
ZOTERO_LIBRARY_TYPE=user
```

**3. Restart the app.** On startup the agent auto-connects (in a background
thread, non-blocking) and the following **read-only** tools become available
to the agent under `mcp__zotero__*`:

| Tool | Purpose |
|------|---------|
| `mcp__zotero__zotero_search_items` | Search your library by query |
| `mcp__zotero__zotero_item_metadata` | Full metadata for an item |
| `mcp__zotero__zotero_item_fulltext` | Full text (PDF) of an item |

You can also trigger/reconnect manually by asking the agent to call
`connect_mcp(name="zotero")`. Missing credentials or a failed server startup
never block the app — the connection simply skips with a log message.

---

## 🛠 Skills & Workflows

| Skill | Description |
|-------|-------------|
| 🔍 **search-paper** | 4-layer degradation search (Memory→KG→Vector→arXiv) |
| 📖 **draft-lit-review** | KG-powered literature review drafting |
| 🕳️ **find-research-gap** | Structured gap discovery via KG analysis |
| 🎯 **targeted-editing** | Section-level editing with Manuscript Memory |
| 📐 **paper-structure** | IMRaD structure + argument flow guidance |
| 📝 **latex-writing** | LaTeX best practices and conventions |

---

## 📄 License

Tandem Scholar is released under the [MIT License](LICENSE).
