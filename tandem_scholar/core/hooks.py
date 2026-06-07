"""
Observability Hooks — print/log key operations as they happen.

All hooks use a simple print-based format with ANSI colors for readability.
Import and call these at the integration points across the harness.
"""

from __future__ import annotations

# ANSI escape codes
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_MAGENTA = "\033[35m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def on_tool_call(tool_name: str, inputs: dict) -> None:
    """Called when any tool is about to be executed."""
    short = _format_tool_inputs(tool_name, inputs)
    print(f"{_CYAN}  🔧 {tool_name}{_RESET} {short}")


def on_model_select(decision) -> None:
    """Called when the ModelRouter selects a model."""
    icon = "☁️" if decision.provider == "cloud" else "💻"
    print(f"{_BOLD}[Router] {icon} [{decision.provider}] {decision.model}{_RESET} " f"({decision.reason}) conf={decision.confidence:.1f}")


def on_subagent_start(prompt: str, description: str = "subtask") -> None:
    """Called when a subagent is spawned."""
    short_prompt = prompt[:80].replace("\n", " ") + ("..." if len(prompt) > 80 else "")
    print(f"{_MAGENTA}{_BOLD}  🤖 subagent [{description}]{_RESET}: {short_prompt}")


def on_subagent_done(description: str = "subtask", result: str = "") -> None:
    """Called when a subagent completes."""
    short_result = result[:100].replace("\n", " ") + ("..." if len(result) > 100 else "")
    print(f"{_GREEN}  ✅ subagent [{description}] done{_RESET}: {short_result}")


def on_teammate_spawn(name: str, role: str, prompt: str) -> None:
    """Called when a persistent teammate is spawned."""
    short_prompt = prompt[:80].replace("\n", " ") + ("..." if len(prompt) > 80 else "")
    print(f"{_YELLOW}{_BOLD}  👥 teammate [{name}]{_RESET} ({role}): {short_prompt}")


def on_teammate_status(name: str, status: str) -> None:
    """Called when a teammate's status changes."""
    emoji = {"working": "⚡", "idle": "💤", "shutdown": "🛑"}.get(status, "📌")
    print(f"{_YELLOW}  {emoji} [{name}] → {status}{_RESET}")


# ---------------------------------------------------------------------------
# Smart input formatting — different tools display differently
# ---------------------------------------------------------------------------
def _format_tool_inputs(name: str, inputs: dict) -> str:
    """Format tool inputs for one-line display: only show key identifiers."""

    # File-system tools: only show path
    if name in ("read_file", "write_file", "edit_file", "compile_latex"):
        p = inputs.get("path", inputs.get("filePath", inputs.get("file_path", "")))
        s = inputs.get("startLine")
        e = inputs.get("endLine")
        if s:
            return f"{p} L{s}-{e or 'EOF'}"
        return str(p) if p else ""

    # Search tools: show pattern + path
    if name in ("grep_search", "file_search"):
        query = inputs.get("query", inputs.get("pattern", ""))
        include = inputs.get("includePattern", inputs.get("path", ""))
        parts = []
        if query:
            parts.append(f'"{_trunc(str(query), 40)}"')
        if include:
            parts.append(f"in {_trunc(str(include), 30)}")
        return " ".join(parts)

    # Task tools: show key fields
    if name == "task_create":
        return _trunc(str(inputs.get("subject", "")), 50)
    if name in ("task_update", "task_get"):
        return f"#{inputs.get('task_id', '')}"
    if name == "task_list":
        return str(inputs.get("paper_id", "")) if inputs.get("paper_id") else ""

    # Subagent / teammate spawn
    if name == "task":
        desc = inputs.get("description", "")
        prompt = _trunc(str(inputs.get("prompt", "")), 40)
        return f"[{desc}] {prompt}"
    if name == "spawn_teammate":
        return f"{inputs.get('name', '')} ({inputs.get('role', '')})"

    # Background / compaction
    if name == "background_run":
        return _trunc(str(inputs.get("command", "")), 60)
    if name == "compact":
        focus = inputs.get("focus", "")
        return _trunc(str(focus), 40) if focus else ""

    # Message tools
    if name == "send_message":
        return f"→{inputs.get('to', '')}: {_trunc(str(inputs.get('content', '')), 30)}"
    if name == "broadcast":
        return _trunc(str(inputs.get("content", "")), 50)

    # Default: show all inputs briefly
    return _format_all_inputs(inputs)


def _trunc(s: str, n: int) -> str:
    """Truncate string and replace newlines."""
    s = s.replace("\n", "\\n")
    return s[:n] + "…" if len(s) > n else s


def _format_all_inputs(inputs: dict, max_len: int = 40) -> str:
    """Generic input formatter for unrecognized tools."""
    parts = []
    for k, v in inputs.items():
        s = _trunc(str(v), max_len)
        parts.append(f"{k}={s}")
    return ", ".join(parts)
