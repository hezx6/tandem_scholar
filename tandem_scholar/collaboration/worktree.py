"""
Worktree Isolation — git-worktree-based task isolation.

Each paper-writing task can be bound to an isolated git worktree,
allowing parallel work on different sections without interference.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from tandem_scholar.config import TASKS_DIR, WORKDIR, WORKTREES_DIR

VALID_WT_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def validate_worktree_name(name: str) -> str | None:
    if not name:
        return "Worktree name cannot be empty"
    if name in (".", ".."):
        return f"'{name}' is not a valid worktree name"
    if not VALID_WT_NAME.match(name):
        return f"Invalid worktree name '{name}': " "only letters, digits, dots, underscores, dashes (1-64 chars)"
    return None


def run_git(args: list[str]) -> tuple[bool, str]:
    try:
        r = subprocess.run(
            ["git"] + args,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (r.stdout + r.stderr).strip()
        return r.returncode == 0, out[:5000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return False, "Error: git timeout"


def _load_task(task_id: str) -> dict:
    path = TASKS_DIR / f"{task_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Task {task_id} not found")
    return json.loads(path.read_text())


def _save_task(task: dict) -> None:
    (TASKS_DIR / f"{task['id']}.json").write_text(json.dumps(task, indent=2))


def _count_worktree_changes(path: Path) -> tuple[int, int]:
    try:
        r1 = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        files = len([l for l in r1.stdout.strip().splitlines() if l.strip()])
        r2 = subprocess.run(
            ["git", "log", "@{push}..HEAD", "--oneline"],
            cwd=path,
            capture_output=True,
            text=True,
            timeout=10,
        )
        commits = len([l for l in r2.stdout.strip().splitlines() if l.strip()])
        return files, commits
    except Exception:
        return -1, -1


def _log_event(event_type: str, worktree_name: str, task_id: str = "") -> None:
    event = {
        "type": event_type,
        "worktree": worktree_name,
        "task_id": task_id,
        "ts": time.time(),
    }
    events_file = WORKTREES_DIR / "events.jsonl"
    with open(events_file, "a") as f:
        f.write(json.dumps(event) + "\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def create_worktree(name: str, task_id: str = "") -> str:
    """Create an isolated git worktree, optionally bound to a task."""
    err = validate_worktree_name(name)
    if err:
        return f"Error: {err}"

    if task_id:
        try:
            _load_task(task_id)
        except FileNotFoundError:
            return f"Error: task {task_id} not found"

    path = WORKTREES_DIR / name
    if path.exists():
        return f"Worktree '{name}' already exists at {path}"

    ok, result = run_git(["worktree", "add", str(path), "-b", f"wt/{name}", "HEAD"])
    if not ok:
        return f"Git error: {result}"

    if task_id:
        task = _load_task(task_id)
        task["worktree"] = name
        _save_task(task)

    _log_event("create", name, task_id)
    print(f"  \033[33m[worktree] created: {name} at {path}\033[0m")
    return f"Worktree '{name}' created at {path}"


def remove_worktree(name: str, discard_changes: bool = False) -> str:
    """Remove a worktree.  Refuses if uncommitted changes exist."""
    err = validate_worktree_name(name)
    if err:
        return f"Error: {err}"

    path = WORKTREES_DIR / name
    if not path.exists():
        return f"Worktree '{name}' not found"

    if not discard_changes:
        files, commits = _count_worktree_changes(path)
        if files < 0:
            return "Cannot verify status. Use discard_changes=true to force."
        if files > 0 or commits > 0:
            return f"Worktree '{name}' has {files} file(s), {commits} commit(s). " "Use discard_changes=true or keep_worktree."

    ok1, _ = run_git(["worktree", "remove", str(path), "--force"])
    if not ok1:
        return f"Failed to remove worktree '{name}'"

    run_git(["branch", "-D", f"wt/{name}"])
    _log_event("remove", name)
    print(f"  \033[33m[worktree] removed: {name}\033[0m")
    return f"Worktree '{name}' removed"


def keep_worktree(name: str) -> str:
    """Keep a worktree for manual review."""
    err = validate_worktree_name(name)
    if err:
        return f"Error: {err}"
    _log_event("keep", name)
    return f"Worktree '{name}' kept for review (branch: wt/{name})"
