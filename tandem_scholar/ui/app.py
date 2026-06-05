"""
Chainlit UI for Tandem Scholar — streaming agent with tool-call visibility.

Start with:
    chainlit run tandem_scholar/ui/app.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import chainlit as cl
from anthropic import Anthropic

from tandem_scholar.config import ANTHROPIC_BASE_URL, MODEL, WORKDIR
from tandem_scholar.core.background import BackgroundManager
from tandem_scholar.core.context_compact import CompactionManager, compact_history
from tandem_scholar.core.cron import CronScheduler
from tandem_scholar.core.permissions import trigger_hooks
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.collaboration.message_bus import MessageBus
from tandem_scholar.collaboration.protocols import ProtocolManager
from tandem_scholar.collaboration.team import TeammateManager
from tandem_scholar.knowledge.memory import MemoryManager
from tandem_scholar.knowledge.manuscript_memory import ManuscriptMemory
from tandem_scholar.knowledge.skill_loader import SkillLoader
from tandem_scholar.planning.task_system import TaskManager
from tandem_scholar.planning.todo import TodoManager
from tandem_scholar.plugins.mcp import MCPManager
from tandem_scholar.tools.academic_tools import create_academic_tools
from tandem_scholar.tools.base_tools import create_base_tools
from tandem_scholar.collaboration.subagent import run_subagent

# ---------------------------------------------------------------------------
# Shared state (same as main.py)
# ---------------------------------------------------------------------------
client = Anthropic(base_url=ANTHROPIC_BASE_URL)
TODO = TodoManager()
SKILLS = SkillLoader()
TASK_MGR = TaskManager()
MEMORY = MemoryManager()
MANUSCRIPT_MEMORY = ManuscriptMemory()
MANUSCRIPT_MEMORY.refresh()
BG = BackgroundManager()
BUS = MessageBus()
PROTOCOLS = ProtocolManager()
MCP = MCPManager()
CRON = CronScheduler()
TEAM = TeammateManager(BUS, TASK_MGR)
COMPACTION = CompactionManager(focus="paper structure and key decisions")
CRON.start()

TOOLS = create_base_tools(todo=TODO)
TOOLS.merge(create_academic_tools())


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
    TOOLS.register(name="memory_write", description="Overwrite memory.", parameters={"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}, handler=lambda content: MEMORY.write(content))
    TOOLS.register(name="memory_append", description="Append to memory.", parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, handler=lambda text: MEMORY.append(text))
    TOOLS.register(name="refresh_memory", description="Re-scan manuscript tex/bib.", parameters={"type": "object", "properties": {}}, handler=lambda: MANUSCRIPT_MEMORY.refresh())
    TOOLS.register(
        name="compile_latex",
        description="Compile LaTeX (pdflatex→bibtex→pdflatex×2).",
        parameters={"type": "object", "properties": {"main_file": {"type": "string"}, "output_dir": {"type": "string"}}, "required": ["main_file"]},
        handler=lambda **kw: _compile_latex_wrapper(kw["main_file"], kw.get("output_dir", "")),
    )
    TOOLS.register(name="compact", description="Trigger conversation compression.", parameters={"type": "object", "properties": {"focus": {"type": "string"}}}, handler=lambda focus="": "Manual compression triggered.")


_register_all_tools()

HANDLERS = {name: (lambda n: lambda **kw: TOOLS.dispatch(n, **kw))(name) for name in TOOLS.tool_names}


def _run_subagent(prompt: str, description: str = "subtask") -> str:
    sub_tools = create_base_tools(todo=TodoManager())
    sub_tools.merge(create_academic_tools())
    return run_subagent(prompt, tool_registry=sub_tools, description=description)


def _compile_latex_wrapper(main_file: str, output_dir: str = "") -> str:
    from tandem_scholar.tools.academic_tools import compile_latex

    return compile_latex(main_file, output_dir)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
def assemble_system_prompt() -> str:
    sections = [
        f"You are Tandem Scholar, an AI academic writing agent working at {WORKDIR}.",
        "## Skills Available (use load_skill to access)",
        SKILLS.descriptions,
        "",
        "## Task Tracking",
        "Use task_create / task_update / task_list for multi-section paper planning.",
        "Use TodoWrite for short in-conversation checklists.",
    ]
    memories = MEMORY.context_section()
    if memories:
        sections.extend(["", memories])
    manuscript_ctx = MANUSCRIPT_MEMORY.context_section()
    if manuscript_ctx:
        sections.extend(["", manuscript_ctx])
    sections.extend(
        [
            "",
            "## Important",
            "- Never fabricate citations or data.",
            "- Prefer tools over prose — act, don't explain.",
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
        content=f"# Tandem Scholar\n\nAcademic Writing Agent ready.\n\nModel: **{MODEL}** | Skills: **{len(SKILLS.skills)}** | Authors: **Zixuan He** \n\nHow can I help with your paper?",
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle each user message through the streaming agent loop."""
    messages = cl.user_session.get("messages")
    messages.append({"role": "user", "content": message.content})

    # Stream the agent loop
    msg = cl.Message(content="")
    await msg.send()

    await _streaming_agent_loop(messages, msg)

    cl.user_session.set("messages", messages)


# ---------------------------------------------------------------------------
# Streaming agent loop
# ---------------------------------------------------------------------------
async def _streaming_agent_loop(messages: list, msg: cl.Message):
    """Core loop: stream LLM response, display tool calls in compact blocks."""
    max_iterations = 50
    max_tokens = 8000
    round_num = 0

    for _ in range(max_iterations):
        round_num += 1
        _before_llm_hook(messages)

        tools, handlers = MCP.assemble_tool_pool(TOOLS.definitions, HANDLERS)
        system_prompt = assemble_system_prompt()

        # Stream LLM response into current message
        with client.messages.stream(
            model=MODEL,
            system=system_prompt,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        ) as stream:
            for text in stream.text_stream:
                await msg.stream_token(text)

        final_message = stream.get_final_message()
        messages.append({"role": "assistant", "content": final_message.content})
        await msg.update()

        # No tool calls — agent is done
        if final_message.stop_reason != "tool_use":
            trigger_hooks("Stop", messages)
            return

        # Collect tool calls from this round
        tool_calls = [b for b in final_message.content if b.type == "tool_use"]

        # Build compact tool summary
        lines = []
        results = []
        for block in tool_calls:
            handler = handlers.get(block.name)
            try:
                output = str(handler(**block.input)) if handler else f"Unknown tool: {block.name}"
            except Exception as exc:
                output = f"Tool error ({block.name}): {exc}"

            trigger_hooks("PostToolUse", block, output)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            lines.append(f"{_step_icon(block.name)} `{block.name}` → {_step_detail(block.name, dict(block.input))}")

        if results:
            messages.append({"role": "user", "content": results})

            # Show tools as ONE compact step
            async with cl.Step(name=f"Round {round_num} — {len(tool_calls)} tools", type="tool") as tool_step:
                tool_step.output = "\n".join(lines) if len(lines) <= 10 else "\n".join(lines[:10]) + f"\n\n... and {len(lines) - 10} more"

            # Refresh memory after file writes
            for block in tool_calls:
                if block.name in ("write_file", "edit_file"):
                    MANUSCRIPT_MEMORY.on_file_write(block.input.get("path", ""))

            # Start a fresh message for next round's LLM response
            msg = cl.Message(content="")
            await msg.send()

    await msg.update()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _before_llm_hook(messages: list) -> None:
    """Pre-LLM hook: cron injects, bg notifs, compaction."""
    for job in CRON.consume():
        messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
    notifs = BG.drain()
    if notifs:
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in notifs)
        messages.append({"role": "user", "content": f"<background-results>\n{notif_text}\n</background-results>"})
    COMPACTION.before_llm(messages)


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
        "fetch_paper": "📥",
        "spawn_teammate": "👥",
        "send_message": "✉️",
    }
    return icons.get(name, "🔧")


def _step_detail(name: str, inputs: dict) -> str:
    """One-line summary of what the tool did."""
    if name in ("read_file", "write_file", "edit_file"):
        return str(inputs.get("path", ""))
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
    """Pre-LLM hook: cron injects, bg notifs, compaction."""
    for job in CRON.consume():
        messages.append({"role": "user", "content": f"[Scheduled] {job.prompt}"})
    notifs = BG.drain()
    if notifs:
        notif_text = "\n".join(f"[bg:{n['task_id']}] {n['status']}: {n['result']}" for n in notifs)
        messages.append({"role": "user", "content": f"<background-results>\n{notif_text}\n</background-results>"})
    COMPACTION.before_llm(messages)


def _truncate_output(output: str, max_len: int = 2000) -> str:
    """Truncate tool output for Chainlit display."""
    if len(output) <= max_len:
        return output
    return output[:max_len] + f"\n\n... ({len(output) - max_len} more chars)"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from chainlit.cli import run_chainlit

    run_chainlit(__file__)
