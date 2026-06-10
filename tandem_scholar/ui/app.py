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
from datetime import datetime

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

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
from tandem_scholar.plugins.mcp import MCPManager
from tandem_scholar.tools.academic_tools import create_academic_tools
from tandem_scholar.tools.base_tools import create_base_tools
from tandem_scholar.tools.kg_tools import create_kg_tools
from tandem_scholar.collaboration.subagent import run_subagent
from tandem_scholar.core.model_router import ModelRouter
from tandem_scholar.core.hooks import on_model_select

# ---------------------------------------------------------------------------
# Shared state (same as main.py)
# ---------------------------------------------------------------------------
ROUTER = ModelRouter()
TODO = TodoManager()
SKILLS = SkillLoader()
TASK_MGR = TaskManager()
MANUSCRIPT_MEMORY = ManuscriptMemory()
EXPERIENTIAL = ExperientialMemory()
WORKING = WorkingMemory()


# -- Auto-refresh manuscript memory after writes to tex/bib files --
def _on_file_write(block, output: str) -> None:
    """PostToolUse hook: refresh manuscript cache + record edit in working memory."""
    if block.name in ("write_file", "edit_file"):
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
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        handler=lambda name: SKILLS.load(name),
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
    sections = [
        "# Identity",
        f"You are Tandem Scholar, an AI academic research & writing assistant.",
        f"Working directory: {WORKDIR}",
        "",
        "You specialize in: literature review, method comparison, paper drafting,",
        "citation management, and knowledge-graph-assisted research synthesis.",
        "",
        "You write in formal academic English.",
        "You always ground claims in retrieved evidence — never fabricate.",
    ]

    # ── Skills & Tools ──
    sections.extend(
        [
            "",
            "## Skills vs Tools",
            "- **Skills**: Domain workflows (e.g., literature review, paper outline). ",
            "  Call `load_skill` to load detailed step-by-step instructions before executing.",
            "- **Tools**: Atomic actions (search, read, write, KG query). ",
            "  Always available via the API `tools` parameter.",
            "- **Rule**: For complex multi-step tasks, load the relevant skill FIRST, ",
            "  then use tools to execute each step.",
            "",
            "### Available Skills",
            SKILLS.descriptions,
            "",
            "### Available Tools",
            "Passed via the API's `tools` parameter — always available without loading.",
        ]
    )

    # ── Task Management ──
    sections.extend(
        [
            "",
            "## Task Management",
            "- **task_create / task_update / task_list**: For multi-section paper planning. ",
            "  Use when writing a full paper or a long document with multiple parts.",
            "- **TodoWrite**: For short, in-conversation checklists (3–8 items). ",
            "  Use for quick within-turn plans, not persistent projects.",
            "- **Rule**: Do NOT mix the two systems in one session.",
        ]
    )

    # ── File Operations ──
    sections.extend(
        [
            "",
            "## File Operations",
            "- Do NOT read entire documents unless the user explicitly asks.",
            "- Use `read_file` with line ranges to read only the sections you need.",
            "- Before modifying, re-read the target section to avoid overwriting recent edits.",
            "- When writing, preserve existing formatting (markdown headers, LaTeX, etc.).",
        ]
    )

    # ── Manuscript State ──
    manuscript_ctx = MANUSCRIPT_MEMORY.context_section()
    if manuscript_ctx:
        sections.extend(["", "## Manuscript State", manuscript_ctx])

    # ── Working Memory ──
    working_ctx = WORKING.context_section()
    if working_ctx:
        sections.extend(["", working_ctx])

    # ── Experiential Memory ──
    experiential_ctx = EXPERIENTIAL.context_section()
    if experiential_ctx:
        sections.extend(["", experiential_ctx])

    # ── KG Memory ──
    try:
        from tandem_scholar.memory.forms.planar_memory import GraphStore

        gs = GraphStore()
        gs.connect()
        kg_summary = gs.schema_summary()
        if kg_summary:
            sections.extend(["", "## Knowledge Graph Schema", kg_summary])
    except Exception:
        pass

    # ── GraphRAG Strategy ──
    sections.extend(
        [
            "",
            "## GraphRAG Retrieval Strategy",
            "",
            "### Step 1: Classify your intent",
            "",
            "| Intent | Primary Strategy | Tool | Fallback |",
            "|--------|------------------|------|----------|",
            "| Explain a concept/method | Entity lookup → KG | `search_entity` | `retrieve_chunks` |",
            "| Compare 2+ methods | Relation traversal → subgraph | `explore_relation` | `retrieve_chunks` |",
            "| Summarize a single paper | Paper subgraph | `get_paper_subgraph` | `retrieve_chunks` |",
            "| Write a literature survey | Multi-entity subgraph | `search_entity` → `explore_relation` loop | `retrieve_chunks` |",
            "| Need exact quote / number / formula | KG → paper IDs → vector | `retrieve_chunks` | — |",
            "| Verify a claim across papers | Cross-paper relation | `explore_relation` | `retrieve_chunks` |",
            "",
            "### Step 2: Chain tools when needed",
            "Typical chains:",
            "``",
            "# Understand a method's full context:",
            "search_entity('DistServe') → explore_relation('DistServe') → retrieve_chunks(paper_id='DistServe', query='scheduling algorithm details')",
            "",
            "# Write a survey on LLM serving:",
            "search_entity('LLM serving') → [for each entity] explore_relation(entity) → retrieve_chunks for key findings",
            "``",
            "",
            "### Principle",
            "**Structure first, evidence on demand.**",
            "- Use KG tools (`search_entity`, `explore_relation`, `get_paper_subgraph`) for overview & relationships.",
            "- Use `retrieve_chunks` ONLY when you need precise numbers, quotes, or details the graph lacks.",
            "- After KG retrieval, you usually have enough context to write. Don't over-retrieve.",
        ]
    )

    # ── Academic Writing Standards ──
    sections.extend(
        [
            "",
            "## Academic Writing Rules",
            '- **No fabrication**: Every citation must come from a retrieved source. If unsure, say "I couldn\'t find a source for this claim."',
            "- **Citation format**: Use author-year (e.g., (Zhong et al., 2024)) unless the user specifies otherwise.",
            '- **Hedging**: Use appropriate academic hedging ("may", "suggests", "is likely to") — avoid overclaiming.',
            "- **Synthesis > Summary**: When reviewing literature, synthesize patterns and contrasts, don't just list paper-by-paper.",
            "- **Structure first**: Outline before writing. Use `task_create` for multi-section documents.",
            "- **Evidence grounding**: Any quantitative claim (performance numbers, comparisons) must cite a specific source.",
        ]
    )

    # ── Error Handling ──
    sections.extend(
        [
            "",
            "## Error Handling",
            "- If a tool call fails, retry once. If it fails again, inform the user and suggest alternatives.",
            "- If KG is unavailable, fall back to `retrieve_chunks` (vector-only RAG).",
            "- If no relevant evidence is found, say so explicitly — do NOT fill in with general knowledge.",
        ]
    )

    sections.extend(
        [
            "**Specific rules:**",
            "1. When comparing methods A and B, FIRST check if both are already cited in the current manuscript. If yes, you have:",
            "- The author's own description in Related Work",
            "- Exact citation keys in ref.bib",
            "- arXiv IDs / DOIs for direct fetch",
            "2. When looking up a method mentioned in Manuscript Memory, read the manuscript section FIRST (use line ranges from Manuscript Memory index), then supplement with external sources only if needed.",
            "3. NEVER use search_papers when you already have a precise paper_id from ref.bib. Direct fetch is faster, more precise, and costs less.",
            "4. After reading any file section, briefly note what you learned in memory to avoid re-reading the same content.",
        ]
    )

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Chainlit handlers
# ---------------------------------------------------------------------------
@cl.on_chat_start
async def on_chat_start():
    """Initialize a fresh conversation session."""
    cl.user_session.set("messages", [])
    await cl.Message(
        content=f"# Tandem Scholar\n\nAcademic Writing Agent ready.\n\nModel: **{CLOUD_MODEL}** | Skills: **{len(SKILLS.skills)}** | Authors: **Zixuan He** \n\nHow can I help with your paper?",
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle each user message through the streaming agent loop."""
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": message.content})

    # Create a Step as the thinking panel — supports streaming & auto-scroll
    thinking_step = cl.Step(name="Thinking", type="reasoning")
    thinking_step.output = "Waiting..."
    await thinking_step.send()

    # Stream the agent loop
    msg = cl.Message(content="")
    await msg.send()

    await _streaming_agent_loop(messages, msg, thinking_step)

    # Mark thinking complete
    thinking_step.name = "✅ Answer Complete"
    thinking_step.type = "reasoning"
    thinking_step.output = (thinking_step.output or "") + "\n\nDone."
    await thinking_step.update()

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

    for _ in range(max_iterations):
        round_num += 1
        print(f"\n============ Round {round_num} ================\n")
        await _before_llm_hook(messages, thinking)

        tools, handlers = MCP.assemble_tool_pool(TOOLS.definitions, HANDLERS)
        system_prompt = assemble_system_prompt()

        # --- Model Router: decide which model to use ---
        last_user_msg = ""
        for m in reversed(messages):
            if m["role"] == "user" and isinstance(m.get("content"), str):
                last_user_msg = m["content"]
                break
        decision = ROUTER.route(message=last_user_msg, tool_names=list(TOOLS.tool_names))
        on_model_select(decision)
        _, active_model = ROUTER.get_client(decision)

        # Show model badge + update thinking step
        badge = "☁️" if decision.provider == "cloud" else "💻"
        thinking.output = f" Round {round_num} — [{badge} {active_model}]"
        await thinking.update()

        # Unified streaming call — text streams in real-time, tool calls collected
        try:
            result = ROUTER.create(
                decision,
                model=active_model,
                system=system_prompt,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
            )

            # Stream text chunks to frontend in real-time
            full_text = ""
            for text in result:
                full_text += text
                await msg.stream_token(text)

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

            # Show tools as ONE compact step
            async with cl.Step(name=f"Round {round_num} — Used {len(tool_calls)} tools", type="step") as tool_step:
                tool_step.output = "\n".join(lines) if len(lines) <= 10 else "\n".join(lines[:10]) + f"\n\n... and {len(lines) - 10} more"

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


async def _before_llm_hook(messages: list, thinking: cl.Step | None = None) -> None:
    """Pre-LLM hook: cron injects, bg notifs, todo reminder, compaction."""
    global rounds_since_todo
    updates: list[str] = []

    for job in CRON.consume():
        messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
        updates.append(f"⏰ cron: {job.prompt[:60]}")

    notifs = BG.drain()
    if notifs:
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in notifs)
        messages.append({"role": "user", "content": f"<background-results>\n{notif_text}\n</background-results>"})
        updates.append(f"📬 bg: {len(notifs)} notification(s)")

    if rounds_since_todo >= 3:
        messages.append({"role": "user", "content": "<reminder>Update your todos with TodoWrite.</reminder>"})
        rounds_since_todo = 0

    COMPACTION.before_llm(messages)

    if updates and thinking:
        thinking.output = (thinking.output or "") + "\n" + "\n".join(updates)
        await thinking.update()


def _step_icon(name: str) -> str:
    icons = {
        "read_file": "📖",
        "write_file": "✏️",
        "edit_file": "✂️",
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
    if name in ("read_file", "write_file", "edit_file"):
        p = inputs.get("path", "")
        s = inputs.get("startLine")
        e = inputs.get("endLine")
        if s:
            return f"{p} L{s}-{e or 'EOF'}"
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
