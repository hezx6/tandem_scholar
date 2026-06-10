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


def run_read(path: str, limit: int | None = None, startLine: int | None = None, endLine: int | None = None) -> str:
    try:
        all_lines = _safe_path(path).read_text().splitlines()

        # Line range takes priority
        if startLine is not None:
            # Convert to 0-based index
            s = max(0, startLine - 1)
            e = min(len(all_lines), endLine) if endLine is not None else len(all_lines)
            lines = all_lines[s:e]
            if endLine and endLine > len(all_lines):
                lines.append(f"[warn: file has {len(all_lines)} lines, requested up to {endLine}]")
            return "\n".join(lines)[:MAX_TOOL_OUTPUT]

        # Fallback to limit-based truncation
        if limit and limit < len(all_lines):
            all_lines = all_lines[:limit] + [f"... ({len(all_lines) - limit} more lines)"]
        return "\n".join(all_lines)[:MAX_TOOL_OUTPUT]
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


def run_edit(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    try:
        fp = _safe_path(path)
        text = fp.read_text()
        if old_text not in text:
            return f"Error: Text not found in {path}"
        count = -1 if replace_all else 1
        new = text.replace(old_text, new_text, count)
        fp.write_text(new)
        occurrences = text.count(old_text) if replace_all else 1
        replaced = min(occurrences, new.count(new_text) if replace_all else 1)
        return f"Edited {path} ({replaced} occurrence(s) replaced)"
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
        description="Read file contents from the workspace. Use startLine/endLine to read specific line ranges (supports targeted editing).",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "startLine": {"type": "integer", "description": "First line to read (1-based, inclusive)"},
                "endLine": {"type": "integer", "description": "Last line to read (1-based, exclusive). Defaults to end of file"},
                "limit": {"type": "integer", "description": "Max lines to read (only used when startLine is not set)"},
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
        description="Replace exact text in a file. Set replace_all=true to replace all occurrences.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default: false, replaces first only)"},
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

    # TodoWrite — always register; uses a no‑op when no TodoManager is provided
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
        handler=lambda items: todo.update(items) if todo else "TodoWrite: no TodoManager configured (task list not persisted).",
    )

    return registry
