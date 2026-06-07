#!/usr/bin/env python3
"""
Tandem Scholar — AI Agent Harness for Academic Paper Writing.

Entry point that wires together all harness components and starts
the interactive agent session.

Capabilities:
  - Agent loop + tool dispatch
  - Permission hooks + error recovery
  - Persistent task system with dependencies
  - On-demand skill loading (academic domain)
  - Context compaction (micro / snip / auto / reactive)
  - Background tasks + notification drain
  - Agent teams with message bus
  - Plan approval + shutdown protocols
  - Cron scheduler for time-based triggers
  - MCP plugin system for external tools
  - Git worktree isolation
  - Persistent cross-session memory

Usage:
    python main.py

Environment variables (.env):
    MODEL                 Default model ID
    CLOUD_BASE_URL        OpenAI-compatible API endpoint
    CLOUD_API_KEY         API key for cloud model
    LOCAL_BASE_URL        Local model endpoint (optional)
    LOCAL_MODEL           Local model name (optional)
"""

import json
import os
import sys
import threading
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

load_dotenv(override=True)

from tandem_scholar.config import MODEL, WORKDIR
from tandem_scholar.core.background import BackgroundManager
from tandem_scholar.core.context_compact import CompactionManager, compact_history, reactive_compact
from tandem_scholar.core.cron import CronScheduler
from tandem_scholar.core.error_recovery import (
    RecoveryState,
    handle_max_tokens,
    is_prompt_too_long_error,
    with_retry,
)
from tandem_scholar.core.permissions import register_hook, trigger_hooks
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.collaboration.message_bus import MessageBus
from tandem_scholar.collaboration.protocols import ProtocolManager
from tandem_scholar.collaboration.team import TeammateManager
from tandem_scholar.collaboration.worktree import (
    create_worktree,
    keep_worktree,
    remove_worktree,
)
from tandem_scholar.knowledge.memory import MemoryManager
from tandem_scholar.knowledge.manuscript_memory import ManuscriptMemory
from tandem_scholar.knowledge.skill_loader import SkillLoader
from tandem_scholar.core.model_router import ModelRouter
from tandem_scholar.core.hooks import on_model_select
from tandem_scholar.planning.task_system import TaskManager
from tandem_scholar.planning.todo import TodoManager
from tandem_scholar.plugins.mcp import MCPManager
from tandem_scholar.tools.academic_tools import create_academic_tools
from tandem_scholar.tools.base_tools import create_base_tools
from tandem_scholar.tools.kg_tools import create_kg_tools

# ---------------------------------------------------------------------------
# Global instances
# ---------------------------------------------------------------------------
TODO = TodoManager()
SKILLS = SkillLoader()
TASK_MGR = TaskManager()
MEMORY = MemoryManager()
MANUSCRIPT_MEMORY = ManuscriptMemory()


# -- Auto-refresh manuscript memory after writes to tex/bib files --
def _on_file_write(block, output: str) -> None:
    """PostToolUse hook: refresh manuscript cache after file edits."""
    if block.name in ("write_file", "edit_file"):
        path = block.input.get("path", block.input.get("filePath", ""))
        MANUSCRIPT_MEMORY.on_file_write(path)


register_hook("PostToolUse", _on_file_write)
# Initial scan on startup
MANUSCRIPT_MEMORY.refresh()

ROUTER = ModelRouter()
BG = BackgroundManager()
BUS = MessageBus()
PROTOCOLS = ProtocolManager()
MCP = MCPManager()
CRON = CronScheduler()
TEAM = TeammateManager(BUS, TASK_MGR)
COMPACTION = CompactionManager(focus="paper structure and key decisions")

CRON.start()
rounds_since_todo = 0

# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------
TOOLS = create_base_tools(todo=TODO)
TOOLS.merge(create_academic_tools())
TOOLS.merge(create_kg_tools())

TOOLS.register(name="load_skill", description="Load specialized knowledge by name.", parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, handler=lambda name: SKILLS.load(name))

TOOLS.register(
    name="task_create",
    description="Create a new paper-writing task.",
    parameters={
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "paper_id": {"type": "string"},
            "section": {"type": "string"},
            "description": {"type": "string"},
            "task_type": {"type": "string", "enum": ["writing", "research", "review", "revision", "formatting"]},
            "blocked_by": {"type": "array", "items": {"type": "integer"}},
            "word_count_target": {"type": "integer"},
        },
        "required": ["subject"],
    },
    handler=lambda **kw: TASK_MGR.create(
        kw["subject"],
        paper_id=kw.get("paper_id", "main"),
        section=kw.get("section", ""),
        description=kw.get("description", ""),
        task_type=kw.get("task_type", "writing"),
        blocked_by=kw.get("blocked_by"),
        word_count_target=kw.get("word_count_target", 0),
    ),
)

TOOLS.register(
    name="task_update",
    description="Update a task's status or dependencies.",
    parameters={
        "type": "object",
        "properties": {
            "task_id": {"type": "integer"},
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
            "add_blocked_by": {"type": "array", "items": {"type": "integer"}},
            "remove_blocked_by": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["task_id"],
    },
    handler=lambda **kw: TASK_MGR.update(kw["task_id"], status=kw.get("status"), add_blocked_by=kw.get("add_blocked_by"), remove_blocked_by=kw.get("remove_blocked_by")),
)

TOOLS.register(name="task_list", description="List all tasks with status summary.", parameters={"type": "object", "properties": {"paper_id": {"type": "string"}}}, handler=lambda **kw: TASK_MGR.list_all(kw.get("paper_id")))

TOOLS.register(
    name="task_get", description="Get full details of a task by ID.", parameters={"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"]}, handler=lambda task_id: TASK_MGR.get(task_id)
)

TOOLS.register(
    name="claim_task",
    description="Claim a pending task for the lead agent.",
    parameters={"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"]},
    handler=lambda task_id: TASK_MGR.claim(task_id, "lead"),
)

TOOLS.register(
    name="task",
    description="Spawn a subagent with fresh context for isolated research/writing.",
    parameters={"type": "object", "properties": {"prompt": {"type": "string"}, "description": {"type": "string", "description": "Short description (3-5 words)"}}, "required": ["prompt"]},
    handler=lambda prompt, description="subtask": _run_subagent(prompt, description),
)

TOOLS.register(
    name="background_run",
    description="Run command in background (e.g. LaTeX compilation).",
    parameters={"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]},
    handler=lambda command, timeout=300: BG.run(command, timeout),
)

TOOLS.register(name="check_background", description="Check background task status.", parameters={"type": "object", "properties": {"task_id": {"type": "string"}}}, handler=lambda task_id=None: BG.check(task_id))

TOOLS.register(
    name="spawn_teammate",
    description="Spawn a persistent teammate agent for collaborative writing.",
    parameters={"type": "object", "properties": {"name": {"type": "string"}, "role": {"type": "string"}, "prompt": {"type": "string"}}, "required": ["name", "role", "prompt"]},
    handler=lambda name, role, prompt: TEAM.spawn(name, role, prompt),
)

TOOLS.register(name="list_teammates", description="List all teammates and their status.", parameters={"type": "object", "properties": {}}, handler=lambda: TEAM.list_all())

TOOLS.register(
    name="send_message",
    description="Send a message to a teammate.",
    parameters={"type": "object", "properties": {"to": {"type": "string"}, "content": {"type": "string"}, "msg_type": {"type": "string"}}, "required": ["to", "content"]},
    handler=lambda to, content, msg_type="message": BUS.send("lead", to, content, msg_type),
)

TOOLS.register(name="check_inbox", description="Read and drain the lead agent's inbox (routes protocol responses).", parameters={"type": "object", "properties": {}}, handler=lambda: _format_inbox(_consume_lead_inbox()))

TOOLS.register(
    name="broadcast",
    description="Broadcast a message to all teammates.",
    parameters={"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]},
    handler=lambda content: BUS.broadcast("lead", content, TEAM.member_names()),
)

TOOLS.register(
    name="request_shutdown",
    description="Request a teammate to shut down gracefully.",
    parameters={"type": "object", "properties": {"teammate": {"type": "string"}}, "required": ["teammate"]},
    handler=lambda teammate: PROTOCOLS.request_shutdown(BUS, teammate),
)

TOOLS.register(
    name="request_plan",
    description="Ask a teammate to submit a plan for approval.",
    parameters={"type": "object", "properties": {"teammate": {"type": "string"}, "task": {"type": "string"}}, "required": ["teammate", "task"]},
    handler=lambda teammate, task: BUS.send("lead", teammate, f"Submit plan for: {task}", "message") or f"Asked {teammate} to submit a plan",
)

TOOLS.register(
    name="review_plan",
    description="Approve or reject a submitted plan.",
    parameters={"type": "object", "properties": {"request_id": {"type": "string"}, "approve": {"type": "boolean"}, "feedback": {"type": "string"}}, "required": ["request_id", "approve"]},
    handler=lambda request_id, approve, feedback="": PROTOCOLS.review_plan(BUS, request_id, approve, feedback),
)

TOOLS.register(
    name="schedule_cron",
    description="Schedule a cron job (5-field: min hour dom month dow).",
    parameters={"type": "object", "properties": {"cron": {"type": "string"}, "prompt": {"type": "string"}, "recurring": {"type": "boolean"}, "durable": {"type": "boolean"}}, "required": ["cron", "prompt"]},
    handler=lambda cron, prompt, recurring=True, durable=True: _format_cron_result(CRON.schedule(cron, prompt, recurring, durable)),
)

TOOLS.register(name="list_crons", description="List all registered cron jobs.", parameters={"type": "object", "properties": {}}, handler=lambda: _format_cron_list(CRON.list_all()))

TOOLS.register(name="cancel_cron", description="Cancel a cron job by ID.", parameters={"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}, handler=lambda job_id: CRON.cancel(job_id))

TOOLS.register(
    name="connect_mcp",
    description="Connect to an MCP server and discover its tools.",
    parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    handler=lambda name: f"MCP server '{name}': use mcp_manager.connect() to register.",
)

TOOLS.register(
    name="create_worktree",
    description="Create an isolated git worktree for a task.",
    parameters={"type": "object", "properties": {"name": {"type": "string"}, "task_id": {"type": "string"}}, "required": ["name"]},
    handler=lambda name, task_id="": create_worktree(name, task_id),
)

TOOLS.register(
    name="remove_worktree",
    description="Remove a worktree (refuses if changes exist).",
    parameters={"type": "object", "properties": {"name": {"type": "string"}, "discard_changes": {"type": "boolean"}}, "required": ["name"]},
    handler=lambda name, discard_changes=False: remove_worktree(name, discard_changes),
)

TOOLS.register(name="keep_worktree", description="Keep a worktree for manual review.", parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, handler=keep_worktree)

TOOLS.register(
    name="memory_write", description="Overwrite persistent agent memory.", parameters={"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}, handler=lambda content: MEMORY.write(content)
)

TOOLS.register(name="memory_append", description="Append a note to persistent memory.", parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, handler=lambda text: MEMORY.append(text))

TOOLS.register(
    name="refresh_memory",
    description="Re-scan manuscript tex/bib files and update cached structure memory. Call after major edits.",
    parameters={"type": "object", "properties": {}},
    handler=lambda: MANUSCRIPT_MEMORY.refresh(),
)

TOOLS.register(name="compact", description="Trigger manual conversation compression.", parameters={"type": "object", "properties": {"focus": {"type": "string"}}}, handler=lambda focus="": "Manual compression triggered.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run_subagent(prompt: str, description: str = "subtask") -> str:
    from tandem_scholar.collaboration.subagent import run_subagent

    sub_tools = create_base_tools(todo=TodoManager())
    sub_tools.merge(create_academic_tools())
    return run_subagent(prompt, tool_registry=sub_tools)


def _consume_lead_inbox() -> list[dict]:
    msgs = BUS.read_inbox("lead")
    for msg in msgs:
        meta = msg.get("metadata", {})
        req_id = meta.get("request_id", "")
        msg_type = msg.get("type", "")
        if req_id and msg_type.endswith("_response"):
            PROTOCOLS.match_response(msg_type, req_id, meta.get("approve", False))
    return msgs


def _format_inbox(msgs: list[dict]) -> str:
    if not msgs:
        return "(inbox empty)"
    lines = []
    for m in msgs:
        meta = m.get("metadata", {})
        req_id = meta.get("request_id", "")
        tag = f" [{m['type']} req:{req_id}]" if req_id else f" [{m['type']}]"
        lines.append(f"  [{m['from']}]{tag} {m['content'][:200]}")
    return "\n".join(lines)


def _format_cron_result(result):
    if isinstance(result, str):
        return result
    return f"Scheduled {result.id}: '{result.cron}' -> {result.prompt}"


def _format_cron_list(jobs: list) -> str:
    if not jobs:
        return "No cron jobs."
    return "\n".join(f"  {j.id}: '{j.cron}' -> {j.prompt[:40]} [{'recurring' if j.recurring else 'one-shot'}, {'durable' if j.durable else 'session'}]" for j in jobs)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
def assemble_system_prompt() -> str:
    sections = [
        f"You are Tandem Scholar, an AI academic writing agent working at {WORKDIR}.",
        "",
        "## Available Skills (use load_skill to access detailed instructions)",
        SKILLS.descriptions,
        "",
        "## Available Tools",
        "You have access to tools like read_file, write_file, edit_file, grep_search, " "bash, compile_latex, and many more. These are passed to you via the API's tools parameter. " "Use them freely — they are always available.",
        "",
        "## Task Tracking",
        "Use task_create / task_update / task_list for multi-section paper planning.",
        "Use TodoWrite for short in-conversation checklists.",
    ]
    memories = MEMORY.context_section()
    if memories:
        sections.append("")
        sections.append(memories)
    manuscript_ctx = MANUSCRIPT_MEMORY.context_section()
    if manuscript_ctx:
        sections.append("")
        sections.append(manuscript_ctx)
    # KG Memory — inject schema summary
    try:
        from tandem_scholar.knowledge.kg_memory import KGMemoryManager

        kg = KGMemoryManager()
        kg.connect()
        kg_summary = kg.schema_summary()
        if kg_summary:
            sections.append("")
            sections.append(kg_summary)
    except Exception:
        pass  # KG unavailable — silent degrade
    mcp_names = MCP.server_names
    if mcp_names:
        sections.append("")
        sections.append(f"Connected MCP servers: {', '.join(mcp_names)}")
    sections.append("")
    sections.append("## GraphRAG Retrieval Strategy (Intent-driven)")
    sections.append("Before writing, classify your intent and choose the right tool:")
    sections.append("")
    sections.append("| Intent | Strategy | Tool |")
    sections.append("|--------|----------|------|")
    sections.append("| Explain a concept/method | Entity lookup → KG only | `search_entity` |")
    sections.append("| Compare two methods | Relation reasoning → subgraph | `explore_relation` |")
    sections.append("| Summarize a single paper | Local structure → subgraph | `get_paper_subgraph` |")
    sections.append("| Need exact quote/data | KG → paper IDs → vector RAG | `retrieve_chunks` |")
    sections.append("")
    sections.append("**Principle: Summary first, evidence on demand.** ")
    sections.append("Use `search_entity`/`explore_relation`/`get_paper_subgraph` for structure. ")
    sections.append("ONLY call `retrieve_chunks` when you need precise numbers, quotes, or ")
    sections.append("detailed evidence that the graph summaries don't provide.")
    sections.append("")
    sections.append("## Important")
    sections.append("- Never fabricate citations or data.")
    sections.append("- Prefer tools over prose — act, don't explain.")
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Pre-LLM hook
# ---------------------------------------------------------------------------
def _before_llm_hook(messages: list) -> None:
    global rounds_since_todo
    for job in CRON.consume():
        messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
        print(f"  \033[35m[cron inject] {job.prompt[:60]}\033[0m")
    notifs = BG.drain()
    if notifs:
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in notifs)
        messages.append({"role": "user", "content": f"<background-results>\n{notif_text}\n</background-results>"})
    if rounds_since_todo >= 3:
        messages.append({"role": "user", "content": "<reminder>Update your todos with TodoWrite.</reminder>"})
        rounds_since_todo = 0
    COMPACTION.before_llm(messages)


# ---------------------------------------------------------------------------
# Handler map
# ---------------------------------------------------------------------------
HANDLERS = {name: (lambda n: lambda **kw: TOOLS.dispatch(n, **kw))(name) for name in TOOLS.tool_names}
agent_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Agent turn
# ---------------------------------------------------------------------------
def agent_turn(messages: list):
    global rounds_since_todo
    state = RecoveryState()
    max_tokens = 8000

    while True:
        _before_llm_hook(messages)

        tools, handlers = MCP.assemble_tool_pool(TOOLS.definitions, HANDLERS)
        system_prompt = assemble_system_prompt()

        # --- Model Router: decide which model to use ---
        last_user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user" and isinstance(m.get("content"), str):
                last_user_msg = m["content"]
                break
        decision = ROUTER.route(
            message=last_user_msg,
            tool_names=list(TOOLS.tool_names),
        )
        on_model_select(decision)
        active_client, active_model = ROUTER.get_client(decision)

        try:
            result = ROUTER.create(
                decision,
                model=active_model,
                system=system_prompt,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
            )
            # CLI mode: always has tools, so create() returns (stop_reason, content)
            stop_reason, content = result
        except Exception as exc:
            ROUTER.report_error(decision.provider)
            if is_prompt_too_long_error(exc) and not state.has_attempted_reactive_compact:
                messages[:] = reactive_compact(messages)
                state.has_attempted_reactive_compact = True
                continue
            messages.append({"role": "assistant", "content": [{"type": "text", "text": f"[Error] {type(exc).__name__}: {exc}"}]})
            return

        messages.append({"role": "assistant", "content": content})

        if stop_reason == "max_tokens":
            new_max = handle_max_tokens(messages, {"stop_reason": "max_tokens", "content": content}, state)
            if new_max < 0:
                return
            if new_max > max_tokens:
                max_tokens = new_max
                continue
            continue

        if stop_reason != "tool_use":
            trigger_hooks("Stop", messages)
            return

        results = []
        compacted_now = False
        for block in response.content:
            if block.type != "tool_use":
                continue

            if block.name == "compact":
                messages[:] = compact_history(messages)
                messages.append({"role": "user", "content": "[Compacted. Continue with summarized context.]"})
                compacted_now = True
                break

            blocked = trigger_hooks("PreToolUse", block)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(blocked)})
                continue

            handler = handlers.get(block.name)
            try:
                output = str(handler(**block.input)) if handler else f"Unknown tool: {block.name}"
            except Exception as exc:
                output = f"Tool error ({block.name}): {exc}"

            trigger_hooks("PostToolUse", block, output)

            if block.name == "TodoWrite":
                rounds_since_todo = 0
            else:
                rounds_since_todo += 1

            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        if compacted_now:
            continue
        messages.append({"role": "user", "content": results})


# ---------------------------------------------------------------------------
# Cron autorun
# ---------------------------------------------------------------------------
def cron_autorun_loop(history: list):
    while True:
        time.sleep(1)
        fired = CRON.consume()
        if not fired:
            continue
        with agent_lock:
            for job in fired:
                history.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
                print(f"  \033[35m[cron auto] {job.prompt[:60]}\033[0m")
            agent_turn(history)


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------
def main():
    print(f"╔══════════════════════════════════════════════════╗")
    print(f"║     Tandem Scholar — Academic Writing Agent      ║")
    print(f"║     Model: {MODEL:<36}║")
    print(f"║     Skills: {len(SKILLS.skills):<36}║")
    print(f"║     MCP: {len(MCP.server_names):<38}║")
    print(f"╚══════════════════════════════════════════════════╝")
    print()
    print("Commands: /tasks /team /skills /memory /crons /help  q/exit")
    print()

    history: list[dict] = []
    threading.Thread(target=cron_autorun_loop, args=(history,), daemon=True).start()

    while True:
        try:
            query = input("\033[36mts >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        query = query.strip()
        if query.lower() in ("q", "exit", ""):
            break

        if query == "/tasks":
            print(TASK_MGR.list_all() + "\n")
            continue
        if query == "/team":
            print(TEAM.list_all() + "\n")
            continue
        if query == "/skills":
            print("Skills:\n" + SKILLS.descriptions + "\n")
            continue
        if query == "/memory":
            content = MEMORY.read(5000)
            print((content if content.strip() else "(no memories)") + "\n")
            continue
        if query == "/crons":
            print(_format_cron_list(CRON.list_all()) + "\n")
            continue
        if query == "/help":
            print("Commands: /tasks /team /skills /memory /crons /help  q/exit\n")
            continue

        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})

        with agent_lock:
            agent_turn(history)

        for msg in reversed(history):
            if msg.get("role") == "assistant":
                content = msg.get("content", [])
                if isinstance(content, list):
                    for block in content:
                        if hasattr(block, "text"):
                            print(block.text)
                break

        inbox = _consume_lead_inbox()
        if inbox:
            history.append({"role": "user", "content": f"[Inbox]\n{_format_inbox(inbox)}"})

        nag = TODO.nag_text()
        if nag:
            print(f"\033[33m{nag}\033[0m")
        print()


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Global instances (singletons shared across the harness)
# ---------------------------------------------------------------------------
TODO = TodoManager()
SKILLS = SkillLoader()
TASK_MGR = TaskManager()
BG = BackgroundManager()
BUS = MessageBus()
TEAM = TeammateManager(BUS, TASK_MGR)
COMPACTION = CompactionManager(focus="paper structure and key decisions")

# ---------------------------------------------------------------------------
# Tool registry — base + academic + orchestration
# ---------------------------------------------------------------------------
TOOLS = create_base_tools(todo=TODO)
TOOLS.merge(create_academic_tools())

# -- Skill loading --
TOOLS.register(
    name="load_skill",
    description="Load specialized knowledge by name. Use before tackling unfamiliar domains.",
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Skill name to load (e.g. paper-structure, latex-writing, literature-review)",
            }
        },
        "required": ["name"],
    },
    handler=lambda name: SKILLS.load(name),
)

# -- Task system tools --
TOOLS.register(
    name="task_create",
    description="Create a new paper-writing task.",
    parameters={
        "type": "object",
        "properties": {
            "subject": {"type": "string"},
            "paper_id": {"type": "string"},
            "section": {"type": "string"},
            "description": {"type": "string"},
            "task_type": {
                "type": "string",
                "enum": ["writing", "research", "review", "revision", "formatting"],
            },
            "blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "word_count_target": {"type": "integer"},
        },
        "required": ["subject"],
    },
    handler=lambda **kw: TASK_MGR.create(
        kw["subject"],
        paper_id=kw.get("paper_id", "main"),
        section=kw.get("section", ""),
        description=kw.get("description", ""),
        task_type=kw.get("task_type", "writing"),
        blocked_by=kw.get("blocked_by"),
        word_count_target=kw.get("word_count_target", 0),
    ),
)

TOOLS.register(
    name="task_update",
    description="Update a task's status or dependencies.",
    parameters={
        "type": "object",
        "properties": {
            "task_id": {"type": "integer"},
            "status": {
                "type": "string",
                "enum": ["pending", "in_progress", "completed"],
            },
            "add_blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "remove_blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
            },
        },
        "required": ["task_id"],
    },
    handler=lambda **kw: TASK_MGR.update(
        kw["task_id"],
        status=kw.get("status"),
        add_blocked_by=kw.get("add_blocked_by"),
        remove_blocked_by=kw.get("remove_blocked_by"),
    ),
)

TOOLS.register(
    name="task_list",
    description="List all tasks with status summary.",
    parameters={
        "type": "object",
        "properties": {
            "paper_id": {"type": "string"},
        },
    },
    handler=lambda **kw: TASK_MGR.list_all(kw.get("paper_id")),
)

TOOLS.register(
    name="task_get",
    description="Get full details of a task by ID.",
    parameters={
        "type": "object",
        "properties": {"task_id": {"type": "integer"}},
        "required": ["task_id"],
    },
    handler=lambda task_id: TASK_MGR.get(task_id),
)

# -- Subagent delegation --
TOOLS.register(
    name="task",
    description="Spawn a subagent with fresh context for research or writing subtasks.",
    parameters={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Task for the subagent"},
            "description": {
                "type": "string",
                "description": "Short description (3-5 words)",
            },
        },
        "required": ["prompt"],
    },
    handler=lambda prompt, description="subtask": _run_subagent(prompt, description),
)

# -- Background tools --
TOOLS.register(
    name="background_run",
    description="Run command in background (e.g. LaTeX compilation).",
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer"},
        },
        "required": ["command"],
    },
    handler=lambda command, timeout=300: BG.run(command, timeout),
)

TOOLS.register(
    name="check_background",
    description="Check background task status. Omit task_id to list all.",
    parameters={
        "type": "object",
        "properties": {"task_id": {"type": "string"}},
    },
    handler=lambda task_id=None: BG.check(task_id),
)

# -- Team tools --
TOOLS.register(
    name="spawn_teammate",
    description="Spawn a persistent teammate agent for collaborative writing.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {"type": "string"},
            "prompt": {"type": "string"},
        },
        "required": ["name", "role", "prompt"],
    },
    handler=lambda name, role, prompt: TEAM.spawn(name, role, prompt),
)

TOOLS.register(
    name="list_teammates",
    description="List all teammates and their status.",
    parameters={"type": "object", "properties": {}},
    handler=lambda: TEAM.list_all(),
)

TOOLS.register(
    name="send_message",
    description="Send a message to a teammate.",
    parameters={
        "type": "object",
        "properties": {
            "to": {"type": "string"},
            "content": {"type": "string"},
            "msg_type": {"type": "string"},
        },
        "required": ["to", "content"],
    },
    handler=lambda to, content, msg_type="message": BUS.send("lead", to, content, msg_type),
)

TOOLS.register(
    name="read_inbox",
    description="Read and drain the lead agent's inbox.",
    parameters={"type": "object", "properties": {}},
    handler=lambda: str(BUS.read_inbox("lead")),
)

TOOLS.register(
    name="broadcast",
    description="Broadcast a message to all teammates.",
    parameters={
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
    },
    handler=lambda content: BUS.broadcast("lead", content, TEAM.member_names()),
)

# -- Compaction --
TOOLS.register(
    name="compact",
    description="Trigger manual conversation compression.",
    parameters={
        "type": "object",
        "properties": {
            "focus": {
                "type": "string",
                "description": "Optional: preserve details about this topic",
            }
        },
    },
    handler=lambda focus="": "Manual compression triggered — will execute on next turn.",
)


# ---------------------------------------------------------------------------
# Subagent helper
# ---------------------------------------------------------------------------
def _run_subagent(prompt: str, description: str = "subtask") -> str:
    """Spawn a subagent with base tools for isolated research/writing."""
    from tandem_scholar.collaboration.subagent import run_subagent

    sub_tools = create_base_tools(todo=TodoManager())
    sub_tools.merge(create_academic_tools())

    return run_subagent(prompt, tool_registry=sub_tools, description=description)


# ---------------------------------------------------------------------------
# Pre-LLM hook — compaction + bg notifications
# ---------------------------------------------------------------------------
def _before_llm_hook(messages: list) -> None:
    """Called before every LLM call: compact context, drain bg notifs."""
    # Drain background notifications
    notifs = BG.drain()
    if notifs:
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in notifs)
        messages.append(
            {
                "role": "user",
                "content": f"<background-results>\n{notif_text}\n</background-results>",
            }
        )

    # Run micro/auto compaction
    COMPACTION.before_llm(messages)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You are Tandem Scholar, an AI academic writing agent working at {WORKDIR}.

Your purpose is to help researchers draft, revise, and polish academic manuscripts.

The manuscript tex files are stored in the 'manuscript' directory. Use tools to read/write files, manage tasks, and collaborate with teammates.

## Skills Available (use load_skill to access)
{SKILLS.descriptions}

## Task Tracking
Use task_create / task_update / task_list for multi-section paper planning.
Use TodoWrite for short in-conversation checklists.

## Important
- Never fabricate citations or data. Use search_papers and fetch_paper.
- Maintain academic integrity at all times.
- Prefer tools over prose — act, don't explain."""


# ---------------------------------------------------------------------------
# Handler map for the agent loop
# ---------------------------------------------------------------------------
HANDLERS = {name: (lambda n: lambda **kw: TOOLS.dispatch(n, **kw))(name) for name in TOOLS.tool_names}


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------
def main():
    print(f"╔══════════════════════════════════════════════╗")
    print(f"║   Tandem Scholar — Academic Writing Agent    ║")
    print(f"║   Model: {MODEL:<34}║")
    print(f"║   Skills: {len(SKILLS.skills):<34}║")
    print(f"╚══════════════════════════════════════════════╝")
    print()
    print("Commands:")
    print("  /tasks    — list all paper tasks")
    print("  /team     — list teammates")
    print("  /skills   — list available skills")
    print("  /help     — show this message")
    print("  q / exit  — quit")
    print()

    history: list[dict] = []
    while True:
        try:
            query = input("\033[36mts >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        query = query.strip()
        if query.lower() in ("q", "exit", ""):
            break

        # REPL commands
        if query == "/tasks":
            print(TASK_MGR.list_all())
            print()
            continue
        if query == "/team":
            print(TEAM.list_all())
            print()
            continue
        if query == "/skills":
            print("Available skills:")
            print(SKILLS.descriptions)
            print()
            continue
        if query == "/help":
            print("Commands: /tasks, /team, /skills, /help, q/exit")
            print()
            continue

        history.append({"role": "user", "content": query})

        run_agent_loop(
            messages=history,
            system_prompt=SYSTEM_PROMPT,
            tools=TOOLS.definitions,
            tool_handlers=HANDLERS,
            on_before_llm=_before_llm_hook,
        )

        # Print final assistant text
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)

        # Nag reminder for todo updates
        nag = TODO.nag_text()
        if nag:
            print(f"\033[33m{nag}\033[0m")
        print()


if __name__ == "__main__":
    main()
