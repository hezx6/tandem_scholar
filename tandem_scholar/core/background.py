"""
Background Tasks — fire-and-forget execution with notification drain.

Long-running operations (LaTeX compilation, literature searches, etc.)
run in background threads.  Completion notifications are drained and
injected before each LLM call so the agent stays informed without
polling.

Derived from: s08_background_tasks.py (learn-claude-code)
"""

from __future__ import annotations

import subprocess
import threading
import uuid
from pathlib import Path

from tandem_scholar.config import MAX_TOOL_OUTPUT, WORKDIR


class BackgroundManager:
    """
    Threaded background execution with a notification queue.

    Usage::

        bg = BackgroundManager()
        bg.run("pdflatex paper.tex")
        # ... agent does other work ...
        notifs = bg.drain()  # -> list of completed-task dicts
    """

    def __init__(self) -> None:
        self._tasks: dict[str, dict] = {}
        self._notifications: list[dict] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def run(self, command: str, timeout: int = 300) -> str:
        """Start command in background thread; return task_id immediately."""
        task_id = str(uuid.uuid4())[:8]
        self._tasks[task_id] = {
            "status": "running",
            "command": command,
            "result": None,
        }
        thread = threading.Thread(
            target=self._execute,
            args=(task_id, command, timeout),
            daemon=True,
        )
        thread.start()
        return f"Background task {task_id} started: {command[:80]}"

    # ------------------------------------------------------------------
    def _execute(self, task_id: str, command: str, timeout: int) -> None:
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=WORKDIR,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = (result.stdout + result.stderr).strip()[:MAX_TOOL_OUTPUT]
            status = "completed"
        except subprocess.TimeoutExpired:
            output = f"Error: Timeout ({timeout}s)"
            status = "timeout"
        except Exception as exc:
            output = f"Error: {exc}"
            status = "error"

        self._tasks[task_id].update(status=status, result=output or "(no output)")

        with self._lock:
            self._notifications.append(
                {
                    "task_id": task_id,
                    "status": status,
                    "command": command[:80],
                    "result": (output or "(no output)")[:500],
                }
            )

    # ------------------------------------------------------------------
    def check(self, task_id: str | None = None) -> str:
        """Check status of one task or list all."""
        if task_id:
            task = self._tasks.get(task_id)
            if task is None:
                return f"Error: Unknown task {task_id}"
            return f"[{task['status']}] {task['command'][:60]}\n" f"{task.get('result') or '(running)'}"
        if not self._tasks:
            return "No background tasks."
        lines = [f"{tid}: [{t['status']}] {t['command'][:60]}" for tid, t in self._tasks.items()]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def drain(self) -> list[dict]:
        """Return and clear all pending completion notifications."""
        with self._lock:
            notifs = list(self._notifications)
            self._notifications.clear()
        return notifs
