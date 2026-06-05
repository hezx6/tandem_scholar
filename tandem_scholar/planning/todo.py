"""
TodoWrite — in-conversation task tracking with nag reminders.

The model tracks its own progress via a TodoManager.  A nag reminder
is injected when the model hasn't updated its todos for a few rounds.

Derived from: s03_todo_write.py (learn-claude-code)
"""

from __future__ import annotations

MAX_TODOS = 20
NAG_AFTER_ROUNDS = 3


class TodoManager:
    """In-memory todo list the model updates via the TodoWrite tool."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self._rounds_since_update = 0

    # ------------------------------------------------------------------
    def update(self, items: list[dict]) -> str:
        """
        Replace the todo list.

        Each item: {"id": str, "content": str, "status": "pending"|"in_progress"|"completed"}
        """
        if len(items) > MAX_TODOS:
            return f"Error: Max {MAX_TODOS} todos allowed"

        validated: list[dict] = []
        in_progress_count = 0

        for i, item in enumerate(items):
            content = str(item.get("content", "")).strip()
            status = str(item.get("status", "pending")).lower()
            item_id = str(item.get("id", str(i + 1)))

            if not content:
                return f"Error: Item {item_id} — content required"
            if status not in ("pending", "in_progress", "completed"):
                return f"Error: Item {item_id} — invalid status '{status}'"
            if status == "in_progress":
                in_progress_count += 1

            validated.append({"id": item_id, "content": content, "status": status})

        if in_progress_count > 1:
            return "Error: Only one task can be in_progress at a time"

        self.items = validated
        self._rounds_since_update = 0
        return self.render()

    # ------------------------------------------------------------------
    def render(self) -> str:
        if not self.items:
            return "No todos."
        lines = []
        for item in self.items:
            marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}[item["status"]]
            lines.append(f"{marker} #{item['id']}: {item['content']}")
        done = sum(1 for t in self.items if t["status"] == "completed")
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def has_open_items(self) -> bool:
        return any(item["status"] != "completed" for item in self.items)

    # ------------------------------------------------------------------
    def nag_text(self) -> str | None:
        """
        Return a nag reminder if the model hasn't updated todos recently.
        Call this after each tool round where TodoWrite was NOT used.
        """
        self._rounds_since_update += 1
        if self._rounds_since_update >= NAG_AFTER_ROUNDS:
            return "<reminder>Update your todos with TodoWrite.</reminder>"
        return None
