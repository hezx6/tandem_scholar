# Tandem Scholar 🎓

> An AI agent harness for academic paper writing — draft, research, revise, and polish scholarly manuscripts.
>
> Features a **GraphRAG knowledge architecture** with intent-driven routing: Knowledge Graph for structure,
> Vector DB for evidence, and Skills for orchestration.

---

## Architecture Overview

### Three-Layer Design: Memory → Tool → Skill

```
┌──────────────────────────────────────────────────────────────────┐
│  Agent Loop (core/agent_loop.py)                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Skills ← orchestrate                                     │   │
│  │  ┌── draft-lit-review ─────────────────────────────────┐ │   │
│  │  │  search_entity → get_paper_subgraph → retrieve_chunks│ │   │
│  │  └──────────────────────────────────────────────────────┘ │   │
│  │  ┌── find-research-gap ────────────────────────────────┐ │   │
│  │  │  explore_relation → coverage matrix → gap report    │ │   │
│  │  └──────────────────────────────────────────────────────┘ │   │
│  │                                                          │   │
│  │  Tools ← atomic capabilities                             │   │
│  │  ┌── Base: read_file, write_file, edit_file, bash ────┐ │   │
│  │  ├── Academic: search_papers, fetch_paper, compile     │ │   │
│  │  ├── GraphRAG: search_entity, explore_relation,        │ │   │
│  │  │             get_paper_subgraph, retrieve_chunks     │ │   │
│  │  └── Orchestration: task, load_skill, compact, ...   ┘ │   │
│  │                                                          │   │
│  │  Memory ← bottom layer                                   │   │
│  │  ┌── Knowledge Graph (Neo4j): entities, relations       │ │   │
│  │  ├── Vector DB (ChromaDB): text chunks via BGE          │ │   │
│  │  ├── Manuscript Memory: tex/bib structural cache        │ │   │
│  │  └── Persistent Memory: cross-session notes             │ │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

### Intent-Driven GraphRAG

The Agent selects retrieval strategy based on **writing intent**:

| Intent | Strategy | Tool |
|--------|----------|------|
| Explain a concept/method | Entity lookup → KG only | `search_entity` |
| Compare two methods | Relation reasoning → subgraph | `explore_relation` |
| Summarize a single paper | Local structure → subgraph | `get_paper_subgraph` |
| Need exact quote/data | KG → paper IDs → vector RAG | `retrieve_chunks` |

**Principle: Summary first, evidence on demand.** The first three tools return graph-structured summaries only. Only `retrieve_chunks` triggers expensive vector RAG.

---

## Project Structure

```
tandem-scholar/
├── main.py                          # CLI entry point + full tool wiring + REPL
├── chainlit.md                      # Chainlit Web UI landing page
├── pyproject.toml                   # Project metadata + dependencies
├── .env                             # API keys + configuration (gitignored)
├── .gitignore
│
├── tandem_scholar/                  # Main package
│   ├── config.py                    # Single source of truth (paths, models, thresholds)
│   │
│   ├── core/                        # Universal harness (domain-agnostic)
│   │   ├── agent_loop.py            #   while tool_use loop
│   │   ├── tool_dispatch.py         #   ToolRegistry (register, merge, dispatch)
│   │   ├── context_compact.py       #   micro/snip/auto/reactive + output budget
│   │   ├── background.py            #   threaded bg execution + notification drain
│   │   ├── error_recovery.py        #   429/529 retry + fallback model + prompt-too-long
│   │   ├── permissions.py           #   PreToolUse/PostToolUse/Stop hooks + security
│   │   ├── cron.py                  #   5-field cron scheduler + durable persistence
│   │   ├── model_router.py          #   Cloud ↔ Local model routing + cost tracking
│   │   └── hooks.py                 #   Model-selection callbacks
│   │
│   ├── planning/                    # Task tracking (adapted for papers)
│   │   ├── todo.py                  #   TodoWrite + nag reminders
│   │   └── task_system.py           #   persistent paper tasks with dependencies
│   │
│   ├── collaboration/               # Multi-agent coordination
│   │   ├── message_bus.py           #   JSONL inbox messaging
│   │   ├── subagent.py              #   fresh-context isolation
│   │   ├── team.py                  #   teammate lifecycle + auto-claim
│   │   ├── protocols.py             #   plan approval + shutdown handshake
│   │   └── worktree.py              #   git worktree isolation per task
│   │
│   ├── knowledge/                   # On-demand domain expertise
│   │   ├── skill_loader.py          #   YAML frontmatter + Layer-1/Layer-2 loading
│   │   ├── memory.py                #   persistent cross-session memory (MEMORY.md)
│   │   ├── manuscript_memory.py     #   tex/bib structural cache (sections, figures, citations)
│   │   └── kg_memory.py             #   Neo4j + ChromaDB dual-track semantic memory
│   │
│   ├── plugins/                     # External tool integration
│   │   └── mcp.py                   #   MCP server discovery + tool-pool merging
│   │
│   ├── tools/                       # Agent capabilities
│   │   ├── base_tools.py            #   bash, read, write, edit, glob, TodoWrite
│   │   ├── academic_tools.py        #   search_papers (arXiv), fetch_paper, compile_latex,
│   │   │                            #   extract_citation, manage_bibliography, check_grammar
│   │   └── kg_tools.py              #   GraphRAG: search_entity, explore_relation,
│   │                                #   get_paper_subgraph, retrieve_chunks
│   │
│   └── ui/                          # Web interface
│       └── app.py                   #   Chainlit UI with streaming + tool-call visibility
│
├── skills/                          # Domain knowledge (loaded on demand)
│   ├── paper-structure/SKILL.md     #   IMRaD structure + argument flow
│   ├── latex-writing/SKILL.md       #   LaTeX best practices
│   ├── literature-review/SKILL.md   #   Systematic review methodology
│   ├── targeted-editing/SKILL.md    #   Section-level editing with Manuscript Memory
│   ├── draft-lit-review/SKILL.md    #   GraphRAG-powered lit review drafting (orchestration)
│   └── find-research-gap/SKILL.md   #   KG-powered gap discovery (orchestration)
│
├── paper_kg/                        # Offline GraphRAG build pipeline (gitignored data)
│   ├── build_kg_vec_offline.py      #   Build script (kept in git)
│   ├── pdf2md.sh                    #   MinerU PDF-to-Markdown wrapper (kept in git)
│   ├── paper_pdf/                   #   PDF sources (gitignored)
│   ├── paper_md/                    #   MinerU parsed markdown (gitignored)
│   ├── chroma_db/                   #   ChromaDB persistent storage (gitignored)
│   └── Models/                      #   BGE embedding model (gitignored)
│
├── manuscript/                      # LaTeX paper project
│   ├── manuscript.tex               #   Main tex file
│   ├── ref.bib                      #   Bibliography
│   ├── IEEEtran.cls                 #   Template class
│   ├── IEEEtran.bst                 #   Bibliography style
│   └── build/                       #   Compilation artifacts (gitignored)
│
└── tests/                           # Test suite
    └── __init__.py
```

---

## Capability Coverage

| Capability | Status | Implementation |
|-----------|--------|---------------|
| **Agent Loop** | ✅ | `core/agent_loop.py` |
| **Tool Dispatch** | ✅ | `core/tool_dispatch.py` |
| **Permission Hooks** | ✅ | `core/permissions.py` |
| **Error Recovery** | ✅ | `core/error_recovery.py` |
| **Model Router** | ✅ | `core/model_router.py` |
| **Cron Scheduler** | ✅ | `core/cron.py` |
| **Background Tasks** | ✅ | `core/background.py` |
| **Context Compaction** | ✅ | `core/context_compact.py` |
| **MCP Plugin System** | ✅ | `plugins/mcp.py` |
| **Multi-Agent Collaboration** | ✅ | `collaboration/` |
| **Plan Approval Protocol** | ✅ | `collaboration/protocols.py` |
| **Worktree Isolation** | ✅ | `collaboration/worktree.py` |
| **Persistent Memory** | ✅ | `knowledge/memory.py` |
| **Manuscript Memory** | ✅ | `knowledge/manuscript_memory.py` |
| **Skill Loader (L1/L2)** | ✅ | `knowledge/skill_loader.py` |
| **Knowledge Graph Memory** | ✅ | `knowledge/kg_memory.py` — Neo4j + ChromaDB |
| **arXiv Search** | ✅ | `tools/academic_tools.py` (real API) |
| **BibTeX Management** | ✅ | `tools/academic_tools.py` (CRUD + dedup) |
| **GraphRAG Tools** | ✅ | `tools/kg_tools.py` — 4 atomic tools |
| **Intent-Driven Retrieval** | ✅ | System prompt routing table |
| **LaTeX Compilation** | ✅ | `tools/academic_tools.py` (pdflatex×3 + bibtex) |
| **Grammar Checking** | ⚠️ | Optional (`pip install language-tool-python`) |
| **Web UI (Chainlit)** | ✅ | `ui/app.py` — streaming + tool visibility |

---

## Getting Started

### Prerequisites
- Python ≥ 3.10
- (Optional) Docker for Neo4j — if using GraphRAG features
- (Optional) Local LLM server — for KG entity extraction

### Installation

```bash
cd tandem-scholar
pip install -e .
```

### Configuration

Create a `.env` file:

```env
# ── Cloud model (OpenAI-compatible, e.g. DeepSeek) ──
CLOUD_BASE_URL=https://api.deepseek.com/beta
CLOUD_API_KEY=your-key-here
CLOUD_MODEL=deepseek-chat

# ── Optional: local model for routing / simple tasks ──
LOCAL_BASE_URL=http://localhost:8000/v1
LOCAL_MODEL=qwen2.5-7b-instruct
LOCAL_API_KEY=not-needed

# ── Neo4j Knowledge Graph (optional) ──
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password-here
```

### Run

#### CLI mode
```bash
python main.py
```

#### Web UI mode
```bash
chainlit run tandem_scholar/ui/app.py --port 8080
```

---

## GraphRAG Pipeline: Building the Knowledge Graph

The offline KG build pipeline converts PDF papers into a dual-track index:

```mermaid
flowchart LR
    PDF[PDF Papers] --> MinerU[MinerU CLI]
    MinerU --> MD[Markdown]
    MD --> Chunk[Text Chunking]
    Chunk --> ChromaDB[(ChromaDB<br/>Vector Store)]
    Chunk --> LLM[Local LLM<br/>Entity Extraction]
    LLM --> KG[(Neo4j<br/>Knowledge Graph)]
    ChromaDB -->|chunk_ids| KG
```

### Step 1: Install dependencies

```bash
# MinerU for PDF parsing
pip install magic-pdf[full]

# BGE embedding model (auto-downloaded by SentenceTransformer)
# Or use offline model at paper_kg/Models/

# Neo4j (Docker)
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/asdfghjk neo4j:latest
```

### Step 2: Parse PDFs

```bash
# Place PDFs in paper_kg/paper_pdf/, then:
mineru -p paper_kg/paper_pdf/ -o paper_kg/paper_md/
```

### Step 3: Build GraphRAG

```bash
python paper_kg/build_kg_vec_offline.py
```

This will:
1. Read parsed Markdown from `paper_kg/paper_md/`
2. Chunk text and embed into ChromaDB
3. Call a local LLM to extract entities (Method/Dataset/Metric/Task) and relationships
4. Write structured knowledge to Neo4j with chunk-ID anchors for cross-retrieval

---

## Philosophy

1. **The model is the agent.** Code just runs the loop.
2. **Start simple, add complexity only when real usage reveals the need.**
3. **Capabilities enable, knowledge informs, constraints focus.**
4. **Trust the model's reasoning — don't pre-specify rigid workflows.**
5. **Graph for structure, vector for evidence — token frugality by design.**

---

## Development Roadmap

- [x] Core harness skeleton (agent loop, tool dispatch, compaction, background)
- [x] Planning layer (TodoWrite + persistent task system for papers)
- [x] Collaboration layer (subagents, message bus, teammate lifecycle)
- [x] Knowledge layer (skill loader + academic skills)
- [x] Web UI (Chainlit streaming with tool-call visibility)
- [x] LaTeX project awareness (multi-file compilation, figure/table discovery, citations)
- [x] Knowledge Graph + Vector DB dual-track architecture (GraphRAG)
- [x] Intent-driven retrieval routing in system prompt
- [x] arXiv API integration (search, fetch, BibTeX extraction)
- [x] Bibliography management (.bib CRUD + deduplication)
- [x] Orchestration Skills (draft-lit-review, find-research-gap)
- [ ] Journal-specific style guide skills
- [ ] Peer review response mode
- [ ] Semantic Scholar / PubMed API integration
- [ ] Full-text PDF ingestion pipeline (auto-MinerU)

---

## License

MIT
