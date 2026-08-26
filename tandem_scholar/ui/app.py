"""
Chainlit UI for Tandem Scholar — streaming agent with tool-call visibility.

Start with:
    chainlit run tandem_scholar/ui/app.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
from datetime import datetime
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import openai
import chainlit as cl

from tandem_scholar.config import CLOUD_MODEL, WORKDIR
from tandem_scholar.core.background import BackgroundManager
from tandem_scholar.core.context_compact import CompactionManager, compact_history, reactive_compact
from tandem_scholar.core.error_recovery import RecoveryState, handle_max_tokens, is_prompt_too_long_error
from tandem_scholar.core.cron import CronScheduler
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
from tandem_scholar.memory.functions.experiential import ExperientialMemory
from tandem_scholar.memory.functions.manuscript_memory import ManuscriptMemory
from tandem_scholar.memory.functions.working import WorkingMemory
from tandem_scholar.core.skill_loader import SkillLoader
from tandem_scholar.planning.task_system import TaskManager
from tandem_scholar.planning.todo import TodoManager
from tandem_scholar.plugins.mcp import MCPManager, MCPStdioClient
from tandem_scholar.tools.academic_tools import create_academic_tools
from tandem_scholar.tools.base_tools import create_base_tools
from tandem_scholar.tools.kg_tools import create_kg_tools
from tandem_scholar.collaboration.subagent import run_subagent
from tandem_scholar.core.model_router import ModelRouter, RouteDecision
from tandem_scholar.core.hooks import on_model_select
from tandem_scholar.core.stream_metrics import SessionStats, log_metrics_entry

# ---------------------------------------------------------------------------
# Shared state (same as main.py)
# ---------------------------------------------------------------------------
ROUTER = ModelRouter()
ROUTER.enable_preference_collection()  # Phase 2: 启动偏好数据收集
TODO = TodoManager()
SKILLS = SkillLoader()
TASK_MGR = TaskManager()
MANUSCRIPT_MEMORY = ManuscriptMemory()
EXPERIENTIAL = ExperientialMemory()
WORKING = WorkingMemory()


# -- Auto-refresh manuscript memory after writes to tex/bib files --
def _on_file_write(block, output: str) -> None:
    """PostToolUse hook: refresh manuscript cache + record edit in working memory."""
    if block.name in ("write_file", "edit_file", "replace_lines", "replace_between_anchors"):
        path = block.input.get("path", block.input.get("filePath", ""))
        MANUSCRIPT_MEMORY.on_file_write(path)
        # Record edit in working memory
        fname = Path(path).name if path else "unknown"
        WORKING.on_edit(path, f"Edited {fname}")


register_hook("PostToolUse", _on_file_write)
MANUSCRIPT_MEMORY.refresh()
BG = BackgroundManager()
BUS = MessageBus()
PROTOCOLS = ProtocolManager()
MCP = MCPManager()


# -- Zotero MCP auto-connect (read-only) --------------------------------
# zotero-mcp (github.com/kujenga/zotero-mcp) only exposes read-only tools:
#   zotero_search_items, zotero_item_metadata, zotero_item_fulltext
ZOTERO_READ_ONLY_TOOLS = [
    "zotero_search_items",
    "zotero_item_metadata",
    "zotero_item_fulltext",
]


def _autoconnect_zotero() -> str:
    """Connect to the Zotero MCP server (zotero-mcp via uvx, stdio)."""
    api_key = os.getenv("ZOTERO_API_KEY", "").strip()
    library_id = os.getenv("ZOTERO_LIBRARY_ID", "").strip()
    if not (api_key and library_id):
        return "Zotero MCP: skipped — set ZOTERO_API_KEY and ZOTERO_LIBRARY_ID in .env to enable"
    if "zotero" in MCP.server_names:
        return "Zotero MCP: already connected"
    env = {
        "ZOTERO_API_KEY": api_key,
        "ZOTERO_LIBRARY_ID": library_id,
        "ZOTERO_LIBRARY_TYPE": os.getenv("ZOTERO_LIBRARY_TYPE", "user").strip(),
    }
    # Pin the version: `@latest` forces uvx to re-resolve and re-prepare its
    # isolated env (downloading ~46 deps incl. pygments) on every cold start.
    # A pinned version lets uvx reuse its cached ephemeral env after the first
    # successful build.  connect_timeout is generous so the first (cold-cache)
    # build has time to finish — otherwise the download gets killed at 30s, the
    # env never gets cached, and every launch re-downloads.
    client = MCPStdioClient(
        "zotero",
        command="uvx",
        args=["zotero-mcp==0.3.1"],
        env=env,
        connect_timeout=120,
    )
    try:
        msg = client.start()
    except Exception as exc:
        return f"Zotero MCP: failed to start: {exc}"
    MCP.connect("zotero", client, allowed_tools=ZOTERO_READ_ONLY_TOOLS)
    return msg


def _connect_mcp(name: str) -> str:
    """Manual MCP connect entry point (exposed to the agent)."""
    if name == "zotero":
        return _autoconnect_zotero()
    return f"MCP server '{name}': unknown server. Supported: 'zotero'."


ZOTERO_MCP_STATUS = "connecting…"


def _background_autoconnect_zotero() -> None:
    """Start the Zotero MCP connection in a daemon thread (non-blocking)."""

    def _run() -> None:
        global ZOTERO_MCP_STATUS
        ZOTERO_MCP_STATUS = _autoconnect_zotero()
        print(f"\033[36m[mcp] {ZOTERO_MCP_STATUS}\033[0m")

    threading.Thread(target=_run, name="zotero-mcp-autoconnect", daemon=True).start()


_background_autoconnect_zotero()
CRON = CronScheduler()
TEAM = TeammateManager(BUS, TASK_MGR)
COMPACTION = CompactionManager(focus="paper structure and key decisions")
CRON.start()
rounds_since_todo = 0

TOOLS = create_base_tools(todo=TODO)
TOOLS.merge(create_academic_tools())
TOOLS.merge(create_kg_tools())


# ---------------------------------------------------------------------------
# Tool registration (mirrors main.py)
# ---------------------------------------------------------------------------
def _register_all_tools():
    TOOLS.register(
        name="load_skill",
        description="Load specialized knowledge by name.",
        parameters={"type": "object", "properties": {"skill_name": {"type": "string", "description": "Name of the skill to load"}}, "required": ["skill_name"]},
        handler=lambda skill_name: SKILLS.load(skill_name),
    )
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
    TOOLS.register(name="task_list", description="List all tasks.", parameters={"type": "object", "properties": {"paper_id": {"type": "string"}}}, handler=lambda **kw: TASK_MGR.list_all(kw.get("paper_id")))
    TOOLS.register(name="task_get", description="Get task details.", parameters={"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"]}, handler=lambda task_id: TASK_MGR.get(task_id))
    TOOLS.register(
        name="task_update",
        description="Update task status.",
        parameters={"type": "object", "properties": {"task_id": {"type": "integer"}, "status": {"type": "string"}}, "required": ["task_id"]},
        handler=lambda **kw: TASK_MGR.update(kw["task_id"], status=kw.get("status")),
    )
    TOOLS.register(
        name="claim_task", description="Claim a pending task.", parameters={"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"]}, handler=lambda task_id: TASK_MGR.claim(task_id, "lead")
    )
    TOOLS.register(
        name="task",
        description="Spawn a subagent for isolated research/writing.",
        parameters={"type": "object", "properties": {"prompt": {"type": "string"}, "description": {"type": "string"}}, "required": ["prompt"]},
        handler=lambda prompt, description="subtask": _run_subagent(prompt, description),
    )
    TOOLS.register(
        name="background_run",
        description="Run command in background.",
        parameters={"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]},
        handler=lambda command, timeout=300: BG.run(command, timeout),
    )
    TOOLS.register(name="check_background", description="Check background tasks.", parameters={"type": "object", "properties": {"task_id": {"type": "string"}}}, handler=lambda task_id=None: BG.check(task_id))
    TOOLS.register(
        name="spawn_teammate",
        description="Spawn a teammate agent.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}, "role": {"type": "string"}, "prompt": {"type": "string"}}, "required": ["name", "role", "prompt"]},
        handler=lambda name, role, prompt: TEAM.spawn(name, role, prompt),
    )
    TOOLS.register(name="list_teammates", description="List teammates.", parameters={"type": "object", "properties": {}}, handler=lambda: TEAM.list_all())
    TOOLS.register(
        name="send_message",
        description="Send message to teammate.",
        parameters={"type": "object", "properties": {"to": {"type": "string"}, "content": {"type": "string"}, "msg_type": {"type": "string"}}, "required": ["to", "content"]},
        handler=lambda to, content, msg_type="message": BUS.send("lead", to, content, msg_type),
    )
    TOOLS.register(
        name="broadcast",
        description="Broadcast to teammates.",
        parameters={"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]},
        handler=lambda content: BUS.broadcast("lead", content, TEAM.member_names()),
    )
    TOOLS.register(
        name="memory_write",
        description="Overwrite memory.",
        parameters={"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]},
        handler=lambda content: EXPERIENTIAL.write_conversation_memory(content),
    )
    TOOLS.register(
        name="memory_append", description="Append to memory.", parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, handler=lambda text: EXPERIENTIAL.append_conversation_memory(text)
    )
    TOOLS.register(name="refresh_memory", description="Re-scan manuscript tex/bib.", parameters={"type": "object", "properties": {}}, handler=lambda: MANUSCRIPT_MEMORY.refresh())
    TOOLS.register(
        name="get_manuscript_summary",
        description="Get structured manuscript summary (sections, figures, bibliography). Call when you need to know paper structure.",
        parameters={"type": "object", "properties": {}},
        handler=lambda: MANUSCRIPT_MEMORY.context_section(),
    )
    TOOLS.register(
        name="compile_latex",
        description="Compile LaTeX (pdflatex→bibtex→pdflatex×2).",
        parameters={"type": "object", "properties": {"main_file": {"type": "string"}, "output_dir": {"type": "string"}}, "required": ["main_file"]},
        handler=lambda **kw: _compile_latex_wrapper(kw["main_file"], kw.get("output_dir", "")),
    )
    TOOLS.register(name="compact", description="Trigger conversation compression.", parameters={"type": "object", "properties": {"focus": {"type": "string"}}}, handler=lambda focus="": "Manual compression triggered.")

    # ── Inbox / Team protocol ──
    TOOLS.register(
        name="check_inbox",
        description="Read and drain the lead agent's inbox (routes protocol responses).",
        parameters={"type": "object", "properties": {}},
        handler=lambda: _format_inbox(_consume_lead_inbox()),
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

    # ── Cron management ──
    TOOLS.register(
        name="schedule_cron",
        description="Schedule a cron job (5-field: min hour dom month dow).",
        parameters={"type": "object", "properties": {"cron": {"type": "string"}, "prompt": {"type": "string"}, "recurring": {"type": "boolean"}, "durable": {"type": "boolean"}}, "required": ["cron", "prompt"]},
        handler=lambda cron, prompt, recurring=True, durable=True: _format_cron_result(CRON.schedule(cron, prompt, recurring, durable)),
    )
    TOOLS.register(
        name="list_crons",
        description="List all registered cron jobs.",
        parameters={"type": "object", "properties": {}},
        handler=lambda: _format_cron_list(CRON.list_all()),
    )
    TOOLS.register(
        name="cancel_cron",
        description="Cancel a cron job by ID.",
        parameters={"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
        handler=lambda job_id: CRON.cancel(job_id),
    )

    # ── MCP / Worktree ──
    TOOLS.register(
        name="connect_mcp",
        description="Connect to an MCP server and discover its tools. Supported: 'zotero'.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        handler=lambda name: _connect_mcp(name),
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
    TOOLS.register(
        name="keep_worktree",
        description="Keep a worktree for manual review.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        handler=keep_worktree,
    )


_register_all_tools()

HANDLERS = {name: (lambda n: lambda **kw: TOOLS.dispatch(n, **kw))(name) for name in TOOLS.tool_names}


def _run_subagent(prompt: str, description: str = "subtask") -> str:
    sub_tools = create_base_tools(todo=TodoManager())
    sub_tools.merge(create_academic_tools())
    sub_tools.merge(create_kg_tools())
    return run_subagent(prompt, tool_registry=sub_tools, description=description)


def _compile_latex_wrapper(main_file: str, output_dir: str = "") -> str:
    from tandem_scholar.tools.academic_tools import compile_latex

    return compile_latex(main_file, output_dir)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
def assemble_system_prompt():
    """
    Assemble the static system prompt.

    Dynamic state (Manuscript Memory, KG Schema) is NOT included here.
    Manuscript Memory is injected via _before_llm_hook on round 1.
    KG tools (search_entity, explore_relation) let the agent discover entities on demand.
    """
    sections = [
        "# Identity",
        f"You are Tandem Scholar, an AI academic research & writing assistant.",
        f"Working directory: {WORKDIR}",
        "",
        "You write in formal academic English and ground all claims in retrieved evidence.",
        "Specialties: literature review, method comparison, paper drafting,",
        "citation management, and knowledge-graph-assisted research synthesis.",
    ]

    # ── Skills vs Tools ──
    sections.extend(
        [
            "",
            "## Skills & Tools",
            "- **Skills** (domain workflows): Call `load_skill` FIRST for complex multi-step tasks.",
            "- **Tools** (atomic actions): Always available via the API `tools` parameter.",
            "",
            "### Available Skills",
            SKILLS.descriptions,
        ]
    )

    # ── Operational Rules (merged: File Ops + Task Mgmt + Specific Rules) ──
    sections.extend(
        [
            "",
            "## Operational Rules",
            "",
            "### File Operations",
            "- Use `read_file` with line ranges; never read entire documents unless asked.",
            "- Re-read target sections before editing to avoid overwriting recent changes.",
            "- Preserve existing formatting (markdown headers, LaTeX syntax).",
            "",
            "### Task Management",
            "- **task_create / task_update / task_list**: For papers with 3+ sections (persistent).",
            "- **TodoWrite**: For short single-turn checklists (3–8 items, in-conversation only).",
            "- Do NOT mix the two systems in one session.",
            "",
            "### Specific Rules",
            "1. When comparing methods, check manuscript & ref.bib FIRST for existing citations.",
            "2. Read manuscript sections (via line ranges) before external searches.",
            "3. NEVER use `search_papers` when you have a precise paper_id from ref.bib.",
            "4. After reading any file, note what you learned in memory to avoid re-reading.",
        ]
    )

    # ── GraphRAG Strategy (compressed from original tutorial-style table) ──
    sections.extend(
        [
            "",
            "## GraphRAG Retrieval Strategy",
            "- **Structure first, evidence on demand**: Use KG tools (`search_entity`, `explore_relation`,",
            "  `get_paper_subgraph`) for overview/relationships. Use `retrieve_chunks` ONLY for exact numbers/quotes.",
            "- **Tool chain**: `search_entity` → `explore_relation` → `retrieve_chunks`.",
            "- **Fallback**: If KG fails, fall back to `retrieve_chunks` (vector-only RAG).",
        ]
    )

    # ── Academic Writing Rules (consolidated, no duplication) ──
    sections.extend(
        [
            "",
            "## Academic Writing Rules",
            "- **No fabrication**: Every citation must come from a retrieved source.",
            '  Say "no source found" if unsure.',
            "- **Citation format**: Use author-year e.g. (Zhong et al., 2024).",
            '- **Hedging**: Use "may", "suggests", "is likely to" — avoid overclaiming.',
            "- **Synthesis > Summary**: Contrast patterns across papers; don't just list them.",
            "- **Evidence grounding**: Quantitative claims must cite a specific retrieved source.",
        ]
    )

    # ── Error Handling ──
    sections.extend(
        [
            "",
            "## Error Handling",
            "- Retry failed tool calls once. If still failing, inform user and suggest alternatives.",
            "- If no relevant evidence is found, state explicitly — do NOT fill in with general knowledge.",
        ]
    )

    # ── Working Memory (lightweight, only when active) ──
    working_ctx = WORKING.context_section()
    if working_ctx:
        sections.extend(["", working_ctx])

    # ── Experiential Memory (strategies only) ──
    experiential_ctx = EXPERIENTIAL.context_section()
    if experiential_ctx:
        sections.extend(["", experiential_ctx])

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Chainlit handlers
# ---------------------------------------------------------------------------
@cl.on_chat_start
async def on_chat_start():
    """Initialize a fresh conversation session."""
    cl.user_session.set("messages", [])
    cl.user_session.set("session_stats", SessionStats())  # streaming latency/throughput
    await cl.Message(
        content=f"# Tandem Scholar\n\nAcademic Writing Agent ready.\n\nModel: **{CLOUD_MODEL}** | Skills: **{len(SKILLS.skills)}** | Authors: **Zixuan He** \n\nHow can I help with your paper?",
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle each user message through the streaming agent loop."""
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": message.content})
    stats: SessionStats = cl.user_session.get("session_stats")
    turn_start = len(stats.calls)

    # Create a Step as the thinking panel — supports streaming & auto-scroll
    thinking_step = cl.Step(name="Thinking", type="reasoning")
    thinking_step.output = "Waiting..."
    await thinking_step.send()

    # Stream the agent loop
    msg = cl.Message(content="")
    await msg.send()

    try:
        await _streaming_agent_loop(messages, msg, thinking_step)
    except Exception as exc:
        import traceback

        print(f"[on_message] Agent loop crashed: {exc}")
        traceback.print_exc()
        await msg.stream_token(f"\n\n❌ **Agent 循环异常**: {exc}")
        await msg.update()

    # Mark thinking complete — only update output, don't change name/type
    # (Step may already be in terminal state after repeated updates in the loop)
    try:
        thinking_step.output = (thinking_step.output or "") + "\n\nDone."
        await thinking_step.update()
    except Exception:
        pass  # silently ignore if step is already finalized

    # ── Per-turn performance summary (collapsible) ──
    await _send_performance_summary(stats, turn_start)

    cl.user_session.set("messages", messages)


# ---------------------------------------------------------------------------
# Streaming agent loop
# ---------------------------------------------------------------------------
async def _streaming_agent_loop(messages: list, msg: cl.Message, thinking: cl.Step):
    """Core loop: stream LLM response, display tool calls in compact blocks."""
    global rounds_since_todo
    max_iterations = 50
    max_tokens = 8000
    round_num = 0
    state = RecoveryState()
    force_cloud = False  # once local fails, permanently use cloud

    for _ in range(max_iterations):
        round_num += 1
        print(f"\n============ Round {round_num} ================\n")
        await _before_llm_hook(messages, thinking, round_num)

        tools, handlers = MCP.assemble_tool_pool(TOOLS.definitions, HANDLERS)
        system_prompt = assemble_system_prompt()

        # --- Model Router: decide which model to use ---
        if not force_cloud:
            last_user_msg = ""
            for m in reversed(messages):
                if m["role"] == "user" and isinstance(m.get("content"), str):
                    last_user_msg = m["content"]
                    break
            decision = ROUTER.route(message=last_user_msg, tool_names=list(TOOLS.tool_names))
        else:
            decision = RouteDecision(
                provider="cloud",
                model=CLOUD_MODEL,
                tools_needed=True,
                selected_tool="",
                confidence=1.0,
                reason="local model unavailable, forcing cloud",
            )

        on_model_select(decision)
        _, active_model = ROUTER.get_client(decision)

        # Show model badge + update thinking step
        badge = "☁️" if decision.provider == "cloud" else "💻"
        thinking.output = f" Round {round_num} — [{badge} {active_model}]"
        await thinking.update()

        # Unified streaming call — text streams in real-time, tool calls collected
        try:
            result = await ROUTER.create(
                decision,
                model=active_model,
                system=system_prompt,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
            )

            # Stream text chunks to frontend in real-time
            full_text = ""
            async for text in result:
                full_text += text
                await msg.stream_token(text)

            # ── Streaming metrics: TTFT / TPOT / throughput ──
            _metrics = result.metrics
            _metrics.round_num = round_num
            stats = cl.user_session.get("session_stats")
            stats.add(_metrics)
            log_metrics_entry(
                {
                    "source": "ui",
                    "conversation": cl.user_session.get("id", ""),
                    "round": round_num,
                    **_metrics.to_dict(),
                }
            )
            mline = _metrics.fmt()
            if mline:
                thinking.output = (thinking.output or "") + f"\n⏱ {mline}"
                await thinking.update()

            # After streaming: check for tool calls collected in-stream
            tool_calls = result.tool_calls
            stop_reason = result.stop_reason

            # Build content blocks (Anthropic-style) for message history
            content_blocks = list(tool_calls)

            if full_text:
                content_blocks.append({"type": "text", "text": full_text})

            final_message = type("obj", (), {"stop_reason": stop_reason, "content": content_blocks})()
        except Exception as exc:
            ROUTER.report_error(decision.provider)

            # ── Local model connection failure → switch all future calls to cloud ──
            if isinstance(exc, openai.APIConnectionError) and decision.provider == "local":
                print(f"[Fallback] Local model connection failed. Switching to cloud ({CLOUD_MODEL}).")
                force_cloud = True
                continue

            # ── Cloud also failed after local already dead → no model available ──
            if force_cloud and decision.provider == "cloud":
                await msg.stream_token("\n\n❌ **无可用模型**：本地模型连接失败，云端模型也无法调用。请检查网络或模型服务状态后重试。")
                return

            # Reactive compact on prompt-too-long errors
            if is_prompt_too_long_error(exc) and not state.has_attempted_reactive_compact:
                messages[:] = reactive_compact(messages)
                state.has_attempted_reactive_compact = True
                continue
            raise

        messages.append({"role": "assistant", "content": final_message.content})
        await msg.update()

        # ── max_tokens escalation ──
        if final_message.stop_reason == "max_tokens":
            new_max = handle_max_tokens(
                messages,
                {"stop_reason": "max_tokens", "content": final_message.content},
                state,
            )
            if new_max < 0:
                return
            if new_max > max_tokens:
                max_tokens = new_max
                continue
            continue

        # No tool calls — agent is done
        if final_message.stop_reason != "tool_use":
            trigger_hooks("Stop", messages)
            # Phase 2: 记录用户隐式接受（无编辑/重新生成 = 路由正确）
            ROUTER.record_outcome(
                prompt=last_user_msg or "",
                was_accepted=True,
            )
            return

        # Build compact tool summary
        lines = []
        results = []
        compacted_now = False

        for block in tool_calls:
            # ── compact tool: manual compression ──
            if block["name"] == "compact":
                messages[:] = compact_history(messages)
                messages.append({"role": "user", "content": "[Compacted. Continue with summarized context.]"})
                compacted_now = True
                break

            # ── PreToolUse permission check ──
            block_obj = type("Block", (), {"name": block["name"], "id": block["id"], "input": block["input"]})()
            blocked = trigger_hooks("PreToolUse", block_obj)
            if blocked:
                results.append({"type": "tool_result", "tool_use_id": block["id"], "content": str(blocked)})
                lines.append(f"🚫 `{block['name']}` → blocked by permission")
                continue

            handler = handlers.get(block["name"])
            try:
                output = str(handler(**block["input"])) if handler else f"Unknown tool: {block['name']}"
            except Exception as exc:
                output = f"Tool error ({block['name']}): {exc}"

            trigger_hooks("PostToolUse", block_obj, output)
            # Truncate oversized tool outputs to avoid context blow-up
            truncated = _truncate_tool_output(output, block.get("id", ""))
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": truncated})
            lines.append(f"{_step_icon(block['name'])} `{block['name']}` → {_step_detail(block['name'], block['input'])}")

        if compacted_now:
            continue

        # Track TodoWrite reminder counter
        has_todo = any(b["name"] == "TodoWrite" for b in tool_calls)
        rounds_since_todo = 0 if has_todo else (rounds_since_todo + 1)

        if results:
            messages.append({"role": "user", "content": results})

            # Stream tool call info into thinking step
            tool_lines = "\n".join(lines) if len(lines) <= 10 else "\n".join(lines[:10]) + f"\n... and {len(lines) - 10} more"
            thinking.output = (thinking.output or "") + "\n\n" + tool_lines
            await thinking.update()

            # Show tools inline in the current message (no collapsible step)
            await msg.stream_token(f"\n\n---\n**Round {round_num} — {len(tool_calls)} tools used**\n{tool_lines}")

            # Start a fresh message for next round's LLM response
            msg = cl.Message(content="")
            await msg.send()

    await msg.update()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_THINKING_STRIP = re.compile(r"^.*?</think>\s*", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Remove thinking/reasoning blocks from text going into message history.

    Handles:
    - DeepSeek R1:  response...<｜end▁of▁thinking｜></think>actual
    - Generic: ...</think>actual
    """
    if not text:
        return text
    # Strip everything up to and including </think>
    text = _THINKING_STRIP.sub("", text).strip()
    # Also strip  response prefix (DeepSeek alternate format)
    text = re.sub(r"^ response\s*", "", text).strip()
    return text


def _truncate_tool_output(output: str, tool_use_id: str = "", max_chars: int = 30_000) -> str:
    """Truncate oversized tool output, persisting full content to disk."""
    if len(output) <= max_chars:
        return output
    from pathlib import Path
    from tandem_scholar.config import TOOL_RESULTS_DIR

    TOOL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = TOOL_RESULTS_DIR / f"{tool_use_id}.txt" if tool_use_id else TOOL_RESULTS_DIR / "unknown.txt"
    if not path.exists():
        path.write_text(output)
    return (
        f"<persisted-output>\n" f"Full output saved to: {path}\n" f"Preview (first {max_chars // 2} chars):\n" f"{output[:max_chars // 2]}\n" f"... (truncated, {len(output) - max_chars // 2} more chars)\n" f"</persisted-output>"
    )


async def _before_llm_hook(messages: list, thinking: cl.Step | None = None, round_num: int = 0) -> None:
    """Pre-LLM hook: manuscript inject (r1), cron, bg notifs, todo, compaction."""
    global rounds_since_todo
    updates: list[str] = []

    # ── Manuscript Memory: inject structured summary on round 1 ──
    if round_num == 1:
        manuscript_ctx = MANUSCRIPT_MEMORY.context_section()
        if manuscript_ctx:
            messages.insert(
                -1,
                {"role": "user", "content": f"<manuscript-summary>\n{manuscript_ctx}\n</manuscript-summary>"},
            )
            updates.append("📄 manuscript state loaded")

    for job in CRON.consume():
        messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
        updates.append(f"⏰ cron: {job.prompt[:60]}")

    notifs = BG.drain()
    if notifs:
        truncated = notifs[:3]
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in truncated)
        if len(notifs) > 3:
            notif_text += f"\n... ({len(notifs) - 3} more, use check_background to view)"
        messages.append({"role": "user", "content": f"<background-results>\n{notif_text}\n</background-results>"})
        updates.append(f"📬 bg: {len(notifs)} notification(s)")

    if rounds_since_todo >= 3:
        messages.append({"role": "user", "content": "<reminder>Update your todos with TodoWrite.</reminder>"})
        rounds_since_todo = 0

    await COMPACTION.before_llm(messages)

    if updates and thinking:
        thinking.output = (thinking.output or "") + "\n" + "\n".join(updates)
        await thinking.update()


def _step_icon(name: str) -> str:
    icons = {
        "read_file": "📖",
        "write_file": "✏️",
        "edit_file": "✂️",
        "replace_lines": "📝",
        "replace_between_anchors": "🔧",
        "bash": "💻",
        "task": "🤖",
        "compile_latex": "📄",
        "grep_search": "🔍",
        "glob": "🌐",
        "TodoWrite": "✅",
        "task_create": "📝",
        "task_list": "📋",
        "refresh_memory": "🔄",
        "search_papers": "🔬",
        "get_paper": "📥",
        "spawn_teammate": "👥",
        "send_message": "✉️",
    }
    return icons.get(name, "🔧")


def _step_detail(name: str, inputs: dict) -> str:
    """One-line summary of what the tool did."""
    if name in ("read_file", "write_file", "edit_file", "replace_lines", "replace_between_anchors"):
        p = inputs.get("path", "")
        s = inputs.get("startLine") or inputs.get("start_line", 0)
        e = inputs.get("endLine") or inputs.get("end_line", 0)
        if s and e:
            return f"{p} L{s}-{e}"
        if s:
            return f"{p} L{s}-EOF"
        if name == "replace_between_anchors":
            ab = str(inputs.get("anchor_before", ""))[:30]
            aa = str(inputs.get("anchor_after", ""))[:30]
            return f"{p} [{ab}...{aa}]"
        return p
    if name == "bash":
        return str(inputs.get("command", ""))[:60]
    if name == "task":
        return str(inputs.get("description", ""))
    if name == "compile_latex":
        return str(inputs.get("main_file", ""))
    if name == "grep_search":
        return f'"{str(inputs.get("query", ""))[:40]}"'
    if name == "task_create":
        return str(inputs.get("subject", ""))[:60]
    if name == "spawn_teammate":
        return f"{inputs.get('name', '')} ({inputs.get('role', '')})"
    if name == "send_message":
        return f"→ {inputs.get('to', '')}"
    return ""


def _truncate_output(output: str, max_len: int = 2000) -> str:
    """Truncate tool output for Chainlit display."""
    if len(output) <= max_len:
        return output
    return output[:max_len] + f"\n\n... ({len(output) - max_len} more chars)"


# ---------------------------------------------------------------------------
# Performance summary (TTFT / TPOT / throughput)
# ---------------------------------------------------------------------------
def _fmt_secs(secs: float | None) -> str:
    if secs is None:
        return "—"
    return f"{secs * 1000:.0f}ms" if secs < 1.0 else f"{secs:.2f}s"


def _fmt_tpot(secs: float | None) -> str:
    return "—" if secs is None else f"{secs * 1000:.0f}ms/tok"


def _fmt_tps(tps: float | None) -> str:
    return "—" if tps is None else f"{tps:.1f} tok/s"


def _avg(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


async def _send_performance_summary(stats: SessionStats, turn_start: int = 0) -> None:
    """Emit a collapsible Performance Step summarizing this turn's LLM calls."""
    turn_calls = stats.calls[turn_start:]
    if not turn_calls:
        return

    turn_avg_ttft = _avg(c.get("ttft") for c in turn_calls)
    turn_avg_tpot = _avg(c.get("tpot") for c in turn_calls)
    turn_avg_tps = _avg(c.get("tokens_per_sec") for c in turn_calls)
    turn_tokens = sum(c.get("completion_tokens", 0) for c in turn_calls)
    turn_wall = sum(c.get("wall_time") or 0.0 for c in turn_calls)

    lines = [
        "### This turn",
        "| Metric | Value |",
        "|---|---|",
        f"| LLM calls (rounds) | {len(turn_calls)} |",
        f"| Avg TTFT | {_fmt_secs(turn_avg_ttft)} |",
        f"| Avg TPOT | {_fmt_tpot(turn_avg_tpot)} |",
        f"| Avg throughput | {_fmt_tps(turn_avg_tps)} |",
        f"| Output tokens | {turn_tokens:,} |",
        f"| Turn wall time | {_fmt_secs(turn_wall)} |",
        "",
        "### Session (cumulative)",
        "| Metric | Value |",
        "|---|---|",
        f"| LLM calls | {stats.count} |",
        f"| Avg TTFT | {_fmt_secs(stats.avg_ttft)} |",
        f"| Avg TPOT | {_fmt_tpot(stats.avg_tpot)} |",
        f"| Avg throughput | {_fmt_tps(stats.avg_tokens_per_sec)} |",
        f"| Total output tokens | {stats.total_completion_tokens:,} |",
        f"| Total wall time | {_fmt_secs(stats.total_wall_time)} |",
        "",
        "### Per-round",
        "| Round | Provider | TTFT | TPOT | tok/s | out |",
        "|---|---|---|---|---|---|",
    ]
    for c in turn_calls:
        lines.append(f"| {c.get('round_num', '?')} | {c.get('provider', '?')} | " f"{_fmt_secs(c.get('ttft'))} | {_fmt_tpot(c.get('tpot'))} | " f"{_fmt_tps(c.get('tokens_per_sec'))} | {c.get('completion_tokens', 0)} |")

    step = cl.Step(name="📊 Performance", type="reasoning")
    step.output = "\n".join(lines)
    await step.send()


# ---------------------------------------------------------------------------
# Inbox / Cron helpers (aligned with main.py)
# ---------------------------------------------------------------------------


def _consume_lead_inbox() -> list[dict]:
    """Read and route protocol responses from the lead agent's inbox."""
    msgs = BUS.read_inbox("lead")
    for msg in msgs:
        meta = msg.get("metadata", {})
        req_id = meta.get("request_id", "")
        msg_type = msg.get("type", "")
        if req_id and msg_type.endswith("_response"):
            PROTOCOLS.match_response(msg_type, req_id, meta.get("approve", False))
    return msgs


def _format_inbox(msgs: list[dict]) -> str:
    """Format inbox messages for the agent."""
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
    """Format the result of CRON.schedule()."""
    if isinstance(result, str):
        return result
    return f"Scheduled {result.id}: '{result.cron}' -> {result.prompt}"


def _format_cron_list(jobs: list) -> str:
    """Format a list of cron jobs for the agent."""
    if not jobs:
        return "No cron jobs."
    return "\n".join(f"  {j.id}: '{j.cron}' -> {j.prompt[:40]} " f"[{'recurring' if j.recurring else 'one-shot'}, " f"{'durable' if j.durable else 'session'}]" for j in jobs)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from chainlit.cli import run_chainlit

    run_chainlit(__file__)
