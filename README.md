# Tandem Scholar

> An AI agent harness for academic paper writing — draft, research, revise, and polish scholarly manuscripts.

## Project Origin

Tandem Scholar was born from a systematic analysis of [learn-claude-code](https://github.com/anthropics/claude-code) — a teaching repository that deconstructs AI agent harness engineering across 20 progressive sessions. The core insight driving this project:

> **"The model IS the agent. The harness is the vehicle."** — Agency (perception, reasoning, action) comes from model training, not from external orchestration code. The harness provides tools, knowledge, context management, and permission boundaries — the model drives.

### What Was Learned

From the source project, we identified a clean separation between **universal harness architecture** (≈60% reusable) and **domain-specific skin** (≈40% to rewrite):

| Layer | Component | Reuse | Adaptation for Academic Writing |
|-------|-----------|-------|-------------------------------|
| **Core** | Agent Loop | ✅ 95% | Unchanged — `while tool_use` is universal |
| **Core** | Tool Dispatch | ✅ 90% | Unchanged — handler-map pattern is universal |
| **Core** | Context Compaction | ✅ 85% | Micro/auto/manual compression; preserve `read_file` + `fetch_paper` + `compile_latex` results |
| **Core** | Background Tasks | ✅ 90% | Unchanged — threaded execution + notification drain |
| **Planning** | TodoWrite | 🔧 60% | Tracking mechanism reusable; task semantics shifted from "code" to "paper sections" |
| **Planning** | Task System | 🔧 40% | JSON persistence + dependency graph reusable; task model rewritten for papers (section, word_count, paper_id) |
| **Collaboration** | Subagents | 🔧 70% | Fresh-context isolation unchanged; subagent tools + system prompt adapted |
| **Collaboration** | Agent Teams | 🔧 80% | MessageBus + lifecycle (spawn/work/idle/shutdown) reusable; roles shifted (lead-author, literature-guru, editor) |
| **Knowledge** | Skill Loader | 🔧 50% | YAML frontmatter + on-demand loading reusable; skills entirely rewritten for academic domain |
| **Tools** | Base Tools | ✅ 95% | bash/read/write/edit unchanged |
| **Tools** | Domain Tools | ❌ 0% | Built from scratch: `search_papers`, `fetch_paper`, `compile_latex`, `check_grammar`, `manage_bibliography`, `extract_citation` |
| **Prompt** | System Prompt | 🔧 20% | Structure referenceable; content completely rewritten for academic writing persona |

### Architecture Decision: Why This Structure

```
tandem-scholar/
├── main.py                          # Entry point + full tool wiring + REPL
├── tandem_scholar/
│   ├── config.py                    # Single source of truth
│   ├── core/                        # Universal harness (domain-agnostic)
│   │   ├── agent_loop.py            #   while tool_use loop
│   │   ├── tool_dispatch.py         #   ToolRegistry
│   │   ├── context_compact.py       #   micro/snip/auto/reactive + output budget
│   │   ├── background.py            #   threaded bg execution + notification drain
│   │   ├── error_recovery.py        #   429/529 retry + fallback model + prompt-too-long
│   │   ├── permissions.py           #   PreToolUse/PostToolUse/Stop hooks + security
│   │   └── cron.py                  #   5-field cron scheduler + durable persistence
│   ├── planning/                    # Task tracking (adapted for papers)
│   │   ├── todo.py                  #   TodoWrite + nag reminders
│   │   └── task_system.py           #   persistent paper tasks with dependencies
│   ├── collaboration/               # Multi-agent coordination
│   │   ├── message_bus.py           #   JSONL inbox messaging
│   │   ├── subagent.py              #   fresh-context isolation
│   │   ├── team.py                  #   teammate lifecycle + auto-claim
│   │   ├── protocols.py             #   plan approval + shutdown handshake
│   │   └── worktree.py              #   git worktree isolation per task
│   ├── knowledge/                   # On-demand domain expertise
│   │   ├── skill_loader.py          #   YAML frontmatter + Layer-1/Layer-2 loading
│   │   └── memory.py                #   persistent cross-session memory (MEMORY.md)
│   ├── plugins/                     # External tool integration
│   │   └── mcp.py                   #   MCP server discovery + tool-pool merging
│   └── tools/                       # Agent capabilities
│       ├── base_tools.py            #   bash, read, write, edit, glob, TodoWrite
│       └── academic_tools.py        #   search_papers, fetch_paper, compile_latex, etc.
├── skills/                          # Domain knowledge (loaded on demand)
│   ├── paper-structure/SKILL.md
│   ├── latex-writing/SKILL.md
│   └── literature-review/SKILL.md
└── tests/
```

### Capability Coverage (vs s20_comprehensive)

| Capability | Status | Implementation |
|-----------|--------|---------------|
| Agent Loop | ✅ | `core/agent_loop.py` |
| Tool Dispatch | ✅ | `core/tool_dispatch.py` |
| Permission Hooks | ✅ | `core/permissions.py` |
| Error Recovery | ✅ | `core/error_recovery.py` |
| Memory System | ✅ | `knowledge/memory.py` |
| Cron Scheduler | ✅ | `core/cron.py` |
| MCP Plugin | ✅ | `plugins/mcp.py` |
| Plan Approval | ✅ | `collaboration/protocols.py` |
| Worktree Isolation | ✅ | `collaboration/worktree.py` |
| Glob Tool | ✅ | `tools/base_tools.py` |
| Snip Compact | ✅ | `core/context_compact.py` |
| Output Budget/Persist | ✅ | `core/context_compact.py` |
| Reactive Compact | ✅ | `core/context_compact.py` |
| Protocol Routing | ✅ | `main.py` (consume_lead_inbox) |

## Philosophy

1. **The model is the agent.** Code just runs the loop.
2. **Start simple, add complexity only when real usage reveals the need.**
3. **Capabilities enable, knowledge informs, constraints focus.**
4. **Trust the model's reasoning — don't pre-specify rigid workflows.**

## Getting Started

### Prerequisites
- Python ≥ 3.10
- An Anthropic API key

### Installation

```bash
cd tandem-scholar
pip install -e .
```

### Configuration

Create a `.env` file:

```env
ANTHROPIC_API_KEY=your-key-here
MODEL_ID=claude-sonnet-4-20250514
```

### Run

```bash
python main.py
```

## Academic Agent Team

Tandem Scholar supports a team of specialized agents:

| Role | Responsibility |
|------|---------------|
| `lead-author` | Coordinates the paper, plans structure, delegates tasks |
| `literature-guru` | Searches databases, extracts citations, identifies gaps |
| `method-writer` | Drafts methodology section with precision |
| `data-analyst` | Runs statistical analyses, generates figures |
| `editor` | Checks grammar, style, formatting, and journal compliance |

## Development Roadmap

- [x] Core harness skeleton (agent loop, tool dispatch, compaction, background)
- [x] Planning layer (TodoWrite + persistent task system adapted for papers)
- [x] Collaboration layer (subagents, message bus, teammate lifecycle)
- [x] Knowledge layer (skill loader + 3 academic skills)
- [ ] Implement academic tool backends (arXiv API, Semantic Scholar, LanguageTool)
- [ ] LaTeX project awareness (multi-file compilation, figure/table discovery)
- [ ] Journal-specific style guide skills
- [ ] Peer review response mode
- [ ] Web UI for paper project dashboard

## License

MIT
