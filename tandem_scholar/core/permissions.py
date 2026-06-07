"""
Permission Hooks — security pipeline for tool execution.

Hooks are event callbacks registered outside individual tool handlers.
They form a pipeline: PreToolUse → (execute) → PostToolUse, plus
UserPromptSubmit and Stop events.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

from tandem_scholar.config import WORKDIR

# ---------------------------------------------------------------------------
# Hook registry
# ---------------------------------------------------------------------------
HOOKS: dict[str, list[Callable]] = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": [],
}


def register_hook(event: str, callback: Callable) -> None:
    """Register a callback for an event type."""
    HOOKS[event].append(callback)


def trigger_hooks(event: str, *args: Any) -> Any | None:
    """
    Fire all callbacks for an event.  The first non-None return value
    short-circuits and is returned (used by PreToolUse to deny execution).
    """
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None


# ---------------------------------------------------------------------------
# Safety primitives
# ---------------------------------------------------------------------------
def _safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


# ---------------------------------------------------------------------------
# Built-in hook implementations
# ---------------------------------------------------------------------------

DENY_LIST = ["rm -rf /", "sudo", "shutdown", "reboot", "mkfs", "dd if="]
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]


def permission_hook(block) -> str | None:
    """
    PreToolUse hook: deny dangerous commands, require user approval
    for destructive operations, and validate file paths.
    """
    # Bash safety
    if block.name == "bash":
        command = block.input.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                return f"Permission denied: '{pattern}' is on the deny list"
        if any(token in command for token in DESTRUCTIVE):
            print(f"\n\033[33m[permission] destructive command\033[0m")
            print(f"  {command}")
            choice = input("  Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"

    # File path validation
    if block.name in ("write_file", "edit_file"):
        path = block.input.get("path", "")
        try:
            _safe_path(path)
        except Exception:
            return f"Permission denied: path escapes workspace: {path}"

    # MCP destructive-looking tools
    if block.name.startswith("mcp__") and "deploy" in block.name:
        print(f"\n\033[33m[permission] MCP destructive-looking tool: " f"{block.name}\033[0m")
        choice = input("  Allow? [y/N] ").strip().lower()
        if choice not in ("y", "yes"):
            return "Permission denied by user"

    return None


def tex_write_guard(block) -> str | None:
    """
    PreToolUse hook: block bash commands that write to .tex/.bib files.

    Forces all manuscript edits through write_file / edit_file, ensuring
    the manuscript memory cache stays consistent.
    """
    if block.name != "bash":
        return None
    command = block.input.get("command", "")

    # Patterns that write/modify files in-place
    write_patterns = [
        r">\s*\S*\.(tex|bib)\b",  # redirection: > file.tex, >> file.bib
        r"sed\s+-i.*\.(tex|bib)\b",  # sed -i file.tex
        r"tee\s+.*\.(tex|bib)\b",  # tee file.tex
        r"\bcp\s+.*\.(tex|bib)\b",  # cp ... file.tex
        r"\bmv\s+.*\.(tex|bib)\b",  # mv ... file.tex
        r"\bdd\s+.*of=.*\.(tex|bib)\b",  # dd of=file.tex
        r"\binstall\s+.*\.(tex|bib)\b",  # install ... file.tex
    ]
    for pattern in write_patterns:
        if re.search(pattern, command):
            return f"⛔ bash edits to .tex/.bib are blocked. " f"Use write_file or edit_file instead " f"(this keeps manuscript memory in sync).\n" f"Blocked command: {command[:100]}"
    return None


def log_hook(block) -> None:
    """PreToolUse hook: log every tool invocation. (Delegated to hooks.py)"""
    pass  # on_tool_call in hooks.py handles this with richer formatting


def large_output_hook(block, output: str) -> None:
    """PostToolUse hook: warn about oversized outputs."""
    name = block.get("name") if isinstance(block, dict) else getattr(block, "name", "?")
    if len(str(output)) > 100_000:
        print(f"\033[33m[HOOK] large output from {name}: " f"{len(str(output))} chars\033[0m")


def user_prompt_hook(query: str) -> None:
    """UserPromptSubmit hook: log user queries."""
    print(f"\033[90m[HOOK] UserPromptSubmit: {WORKDIR}\033[0m")


def stop_hook(messages: list) -> None:
    """Stop hook: summarize tool usage for the turn."""
    tool_count = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            tool_count += sum(1 for item in content if isinstance(item, dict) and item.get("type") == "tool_result")
    print(f"\033[90m[HOOK] Stop: {tool_count} tool result(s)\033[0m")


# -- Register defaults --
register_hook("UserPromptSubmit", user_prompt_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", tex_write_guard)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", stop_hook)
