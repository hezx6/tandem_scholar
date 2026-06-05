"""
Base Tools — read, write, edit, bash, and TodoWrite.

These are the universal tools that every agent (lead, subagent, teammate)
needs for filesystem interaction and progress tracking.

Derived from: s02_tool_use.py (learn-claude-code)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from tandem_scholar.config import MAX_TOOL_OUTPUT, WORKDIR
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.planning.todo import TodoManager


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------
def _safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (result.stdout + result.stderr).strip()
        return out[:MAX_TOOL_OUTPUT] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = _safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:MAX_TOOL_OUTPUT]
    except Exception as exc:
        return f"Error: {exc}"


def run_write(path: str, content: str) -> str:
    try:
        fp = _safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        fp = _safe_path(path)
        text = fp.read_text()
        if old_text not in text:
            return f"Error: Text not found in {path}"
        fp.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_glob(pattern: str) -> str:
    """Find files matching a glob pattern within the workspace."""
    import glob as g

    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------
def create_base_tools(todo: TodoManager | None = None) -> ToolRegistry:
    """
    Build a ToolRegistry with the five universal tools.

    If a TodoManager is provided, TodoWrite is included.
    """
    registry = ToolRegistry()

    registry.register(
        name="bash",
        description="Run a shell command in the workspace.",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        handler=run_bash,
    )

    registry.register(
        name="read_file",
        description="Read file contents from the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
        handler=run_read,
    )

    registry.register(
        name="write_file",
        description="Write content to a file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
        handler=run_write,
    )

    registry.register(
        name="edit_file",
        description="Replace exact text in a file (single occurrence).",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["path", "old_text", "new_text"],
        },
        handler=run_edit,
    )

    registry.register(
        name="glob",
        description="Find files matching a glob pattern in the workspace.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
        handler=run_glob,
    )

    if todo is not None:
        registry.register(
            name="TodoWrite",
            description="Update task list. Track progress on multi-step work.",
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                            },
                            "required": ["id", "content", "status"],
                        },
                    }
                },
                "required": ["items"],
            },
            handler=lambda items: todo.update(items),
        )

    return registry
