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


# ---------------------------------------------------------------------------
# New editing tools — line-based & anchor-based
# ---------------------------------------------------------------------------
def run_replace_lines(path: str, start_line: int, end_line: int, new_content: str) -> str:
    """
    Replace lines [start_line, end_line] (both inclusive, 1-based) with new_content.

    Ideal for rewriting an entire paragraph, abstract, or algorithm block —
    no need to copy the old text.
    """
    try:
        fp = _safe_path(path)
        lines = fp.read_text().splitlines()
        total = len(lines)

        if start_line < 1 or start_line > total:
            return f"Error: start_line={start_line} out of range (file has {total} lines)"
        if end_line < start_line:
            return f"Error: end_line={end_line} < start_line={start_line}"
        if end_line > total:
            end_line = total  # clamp silently

        # Replace the range (0-based indices)
        before = lines[: start_line - 1]
        after = lines[end_line:]  # end_line is inclusive, so slice from end_line
        new_lines = new_content.splitlines() if new_content else []
        result = before + new_lines + after

        fp.write_text("\n".join(result))
        old_len = end_line - start_line + 1
        return f"Replaced lines {start_line}-{end_line} ({old_len} lines → {len(new_lines)} lines) in {path}"
    except Exception as exc:
        return f"Error: {exc}"


def run_replace_between_anchors(
    path: str,
    anchor_before: str,
    anchor_after: str,
    new_content: str,
) -> str:
    """
    Replace text between two unique anchor strings with new_content.

    The anchors MUST each appear exactly once in the file.
    Anchors themselves are NOT replaced — only the content between them.
    Ideal for small local edits (one sentence, one word) without line numbers.
    """
    try:
        fp = _safe_path(path)
        text = fp.read_text()

        # Validate anchors
        count_before = text.count(anchor_before)
        count_after = text.count(anchor_after)
        if count_before == 0:
            return f"Error: anchor_before not found: {anchor_before[:40]}..."
        if count_before > 1:
            return f"Error: anchor_before appears {count_before} times (must be unique). Choose a longer anchor."
        if count_after == 0:
            return f"Error: anchor_after not found: {anchor_after[:40]}..."
        if count_after > 1:
            return f"Error: anchor_after appears {count_after} times (must be unique). Choose a longer anchor."

        # Find anchor positions
        pos_before = text.index(anchor_before)
        pos_after = text.index(anchor_after, pos_before + len(anchor_before))
        if pos_after < pos_before:
            return "Error: anchor_after appears before anchor_before"

        # Replace content between anchors
        prefix = text[: pos_before + len(anchor_before)]
        suffix = text[pos_after:]
        replaced = text[pos_before + len(anchor_before) : pos_after]

        result = prefix + new_content + suffix
        fp.write_text(result)
        return f"Replaced {len(replaced)} chars between anchors in {path} ({len(new_content)} chars inserted)"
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
        name="replace_lines",
        description="Replace lines [start_line, end_line] (inclusive, 1-based) with new content. For rewriting paragraphs, abstracts, or algorithm blocks without copying old text.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "start_line": {"type": "integer", "description": "First line to replace (1-based, inclusive)"},
                "end_line": {"type": "integer", "description": "Last line to replace (1-based, inclusive). Clamped to file end if beyond."},
                "new_content": {"type": "string", "description": "Full replacement text (can be multiline)"},
            },
            "required": ["path", "start_line", "end_line", "new_content"],
        },
        handler=run_replace_lines,
    )

    registry.register(
        name="replace_between_anchors",
        description="Replace text between two unique anchor strings (anchors preserved). For small edits like one sentence or one word. Anchors must each appear exactly once.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "anchor_before": {"type": "string", "description": "Unique text just BEFORE the region to replace. Must appear exactly once."},
                "anchor_after": {"type": "string", "description": "Unique text just AFTER the region to replace. Must appear exactly once."},
                "new_content": {"type": "string", "description": "Text to insert between the anchors"},
            },
            "required": ["path", "anchor_before", "anchor_after", "new_content"],
        },
        handler=run_replace_between_anchors,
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
        description="Update task list. Track progress on multi-step work. Only one task can be `in_progress` at a time.",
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
