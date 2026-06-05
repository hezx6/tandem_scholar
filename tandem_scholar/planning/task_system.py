"""
Task System — persistent, dependency-aware paper-writing tasks.

Tasks are stored as JSON files in .tasks/ so they survive context
compression.  Each task belongs to a paper, targets a section, and
may depend on other tasks.

    .tasks/
      task_1.json  {"id":1, "paper_id":"main", "section":"lit-review", ...}
      task_2.json  {"id":2, "paper_id":"main", "section":"intro",
                     "blocked_by":[1], "status":"pending", ...}

Derived from: s07_task_system.py (learn-claude-code)
"""

from __future__ import annotations

import json
from pathlib import Path

from tandem_scholar.config import TASKS_DIR

VALID_STATUSES = {"pending", "in_progress", "completed"}
VALID_TASK_TYPES = {"writing", "research", "review", "revision", "formatting"}


class TaskManager:
    """
    CRUD for paper-writing tasks persisted as JSON files.

    Each task file::

        {
          "id": 1,
          "paper_id": "main",
          "section": "introduction",
          "subject": "Draft introduction section",
          "description": "Cover motivation, gap, contribution...",
          "type": "writing",
          "status": "pending",
          "blocked_by": [2, 3],
          "owner": "",
          "word_count_target": 800,
          "created_at": "2026-06-05T10:00:00"
        }
    """

    def __init__(self, tasks_dir: Path | None = None) -> None:
        self.dir = tasks_dir or TASKS_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self._next_id = self._max_id() + 1

    # -- helpers -----------------------------------------------------------
    def _max_id(self) -> int:
        ids = [int(f.stem.split("_")[1]) for f in self.dir.glob("task_*.json")]
        return max(ids) if ids else 0

    def _path(self, task_id: int) -> Path:
        return self.dir / f"task_{task_id}.json"

    def _load(self, task_id: int) -> dict:
        path = self._path(task_id)
        if not path.exists():
            raise ValueError(f"Task {task_id} not found")
        return json.loads(path.read_text())

    def _save(self, task: dict) -> None:
        self._path(task["id"]).write_text(json.dumps(task, indent=2, ensure_ascii=False))

    # -- CRUD --------------------------------------------------------------
    def create(
        self,
        subject: str,
        *,
        paper_id: str = "main",
        section: str = "",
        description: str = "",
        task_type: str = "writing",
        blocked_by: list[int] | None = None,
        word_count_target: int = 0,
    ) -> str:
        if task_type not in VALID_TASK_TYPES:
            return f"Error: Invalid type '{task_type}'. Valid: {VALID_TASK_TYPES}"

        task = {
            "id": self._next_id,
            "paper_id": paper_id,
            "section": section,
            "subject": subject,
            "description": description,
            "type": task_type,
            "status": "pending",
            "blocked_by": blocked_by or [],
            "owner": "",
            "word_count_target": word_count_target,
        }
        self._save(task)
        self._next_id += 1
        return json.dumps(task, indent=2, ensure_ascii=False)

    def get(self, task_id: int) -> str:
        return json.dumps(self._load(task_id), indent=2, ensure_ascii=False)

    def update(
        self,
        task_id: int,
        *,
        status: str | None = None,
        add_blocked_by: list[int] | None = None,
        remove_blocked_by: list[int] | None = None,
    ) -> str:
        task = self._load(task_id)

        if status is not None:
            if status not in VALID_STATUSES:
                return f"Error: Invalid status '{status}'. Valid: {VALID_STATUSES}"
            task["status"] = status
            if status == "completed":
                self._clear_dependency(task_id)

        if add_blocked_by:
            task["blocked_by"] = list(set(task["blocked_by"] + add_blocked_by))
        if remove_blocked_by:
            task["blocked_by"] = [x for x in task["blocked_by"] if x not in remove_blocked_by]

        self._save(task)
        return json.dumps(task, indent=2, ensure_ascii=False)

    def _clear_dependency(self, completed_id: int) -> None:
        """Remove completed_id from all other tasks' blocked_by lists."""
        for f in self.dir.glob("task_*.json"):
            task = json.loads(f.read_text())
            if completed_id in task.get("blocked_by", []):
                task["blocked_by"].remove(completed_id)
                self._save(task)

    def claim(self, task_id: int, owner: str) -> str:
        task = self._load(task_id)
        task["owner"] = owner
        task["status"] = "in_progress"
        self._save(task)
        return f"Claimed task #{task_id} for {owner}"

    # -- queries -----------------------------------------------------------
    def list_all(self, paper_id: str | None = None) -> str:
        tasks: list[dict] = []
        for f in sorted(
            self.dir.glob("task_*.json"),
            key=lambda f: int(f.stem.split("_")[1]),
        ):
            task = json.loads(f.read_text())
            if paper_id and task.get("paper_id") != paper_id:
                continue
            tasks.append(task)

        if not tasks:
            return "No tasks."

        lines = []
        for t in tasks:
            marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}.get(t["status"], "[?]")
            section = f" [{t.get('section', '')}]" if t.get("section") else ""
            owner = f" @{t['owner']}" if t.get("owner") else ""
            blocked = f" (blocked by: {t['blocked_by']})" if t.get("blocked_by") else ""
            lines.append(f"{marker} #{t['id']}: {t['subject']}{section}{owner}{blocked}")

        return "\n".join(lines)

    def scan_unclaimed(self) -> list[dict]:
        """Return all unclaimed, unblocked pending tasks."""
        self.dir.mkdir(parents=True, exist_ok=True)
        unclaimed = []
        for f in sorted(self.dir.glob("task_*.json")):
            task = json.loads(f.read_text())
            if task.get("status") == "pending" and not task.get("owner") and not task.get("blocked_by"):
                unclaimed.append(task)
        return unclaimed
