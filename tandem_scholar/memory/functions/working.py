"""
working.py — 工作记忆（当前写作上下文）

轻量级的工作记忆，跟踪当前写作会话的上下文：
  - 当前编辑的文件和章节
  - 写作目标/意图栈
  - 最近 N 次文件变更摘要
  - 临时笔记

扩展了 manuscript_memory.py 的静态解析能力，加入动态上下文。

存储：.memory/working_state.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tandem_scholar.config import MEMORY_DIR


class WorkingMemory:
    """
    工作记忆：跟踪当前写作上下文。

    Usage::

        wm = WorkingMemory()
        wm.set_goal("完成 Introduction 的 literature gap 段落")
        wm.on_edit("manuscript.tex", "添加了 DistServe 的对比")
        wm.set_current_section("Introduction", 45)
        ctx = wm.context_section()
    """

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path or MEMORY_DIR / "working_state.json"
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._state: dict = self._load()
        self._ensure_structure()

        # In-memory only (not persisted)
        self._recent_edits: list[dict] = []

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> dict:
        if self.storage_path.exists():
            try:
                return json.loads(self.storage_path.read_text())
            except json.JSONDecodeError:
                pass
        return {}

    def _save(self) -> None:
        self.storage_path.write_text(json.dumps(self._state, indent=2, ensure_ascii=False))

    def _ensure_structure(self) -> None:
        self._state.setdefault("current_file", "")
        self._state.setdefault("current_section", "")
        self._state.setdefault("current_line", 0)
        self._state.setdefault("goal_stack", [])
        self._state.setdefault("notes", [])
        self._state.setdefault("last_updated", "")

    # ------------------------------------------------------------------
    # 文件/章节跟踪
    # ------------------------------------------------------------------
    def set_current_section(self, section_name: str, line: int = 0) -> None:
        """设置当前正在编辑的章节。"""
        self._state["current_section"] = section_name
        self._state["current_line"] = line
        self._touch()

    def set_current_file(self, file_path: str) -> None:
        """设置当前正在编辑的文件。"""
        self._state["current_file"] = file_path
        self._touch()

    # ------------------------------------------------------------------
    # 写作目标
    # ------------------------------------------------------------------
    def push_goal(self, goal: str) -> int:
        """
        推入一个写作目标到栈顶。

        Returns
        -------
        int
            当前目标栈深度。
        """
        self._state["goal_stack"].append(
            {
                "goal": goal,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._touch()
        self._save()
        return len(self._state["goal_stack"])

    def pop_goal(self) -> dict | None:
        """弹出并返回最近完成的目标。"""
        if self._state["goal_stack"]:
            goal = self._state["goal_stack"].pop()
            self._touch()
            self._save()
            return goal
        return None

    def current_goal(self) -> str:
        """返回当前目标（栈顶）。"""
        if self._state["goal_stack"]:
            return self._state["goal_stack"][-1]["goal"]
        return "(no active goal)"

    def set_goal(self, goal: str) -> None:
        """替换当前目标（清空栈后设置新目标）。"""
        self._state["goal_stack"] = [{"goal": goal, "created_at": datetime.now(timezone.utc).isoformat()}]
        self._touch()
        self._save()

    # ------------------------------------------------------------------
    # 编辑追踪
    # ------------------------------------------------------------------
    def on_edit(self, file_path: str, description: str) -> None:
        """
        记录一次编辑事件。

        参数
        ----
        file_path : str
            被编辑的文件路径。
        description : str
            变更简述（如 "添加了 LoRA 实验结果对比"）。
        """
        self._recent_edits.append(
            {
                "file": file_path,
                "description": description,
                "at": datetime.now(timezone.utc).isoformat(),
            }
        )
        # 仅保留最近 3 次
        if len(self._recent_edits) > 3:
            self._recent_edits = self._recent_edits[-3:]

        self._state["current_file"] = file_path
        self._touch()

    # ------------------------------------------------------------------
    # 临时笔记
    # ------------------------------------------------------------------
    def add_note(self, content: str) -> str:
        """添加一条临时笔记。"""
        note = {
            "id": str(len(self._state["notes"]) + 1),
            "content": content,
            "at": datetime.now(timezone.utc).isoformat(),
        }
        self._state["notes"].append(note)
        self._touch()
        self._save()
        return note["id"]

    def get_notes(self, limit: int = 5) -> list[dict]:
        """获取最近 N 条笔记。"""
        return self._state["notes"][-limit:]

    def clear_notes(self) -> None:
        """清空所有笔记。"""
        self._state["notes"] = []
        self._save()

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def context_section(self) -> str:
        """
        返回工作记忆的精简摘要，用于 system prompt。

        设计为极轻量（<500 chars），避免 token 浪费。
        """
        parts: list[str] = ["## Working Memory"]

        # Current focus
        if self._state["current_file"]:
            sec = self._state["current_section"]
            line = self._state["current_line"]
            loc = f"`{self._state['current_file']}`"
            if sec:
                loc += f" §{sec}"
                if line:
                    loc += f" L{line}"
            parts.append(f"Editing: {loc}")

        # Goal
        goal = self.current_goal()
        if goal and goal != "(no active goal)":
            parts.append(f"Goal: {goal}")

        # Recent edits
        if self._recent_edits:
            parts.append("Recent edits:")
            for edit in self._recent_edits:
                fname = Path(edit["file"]).name
                parts.append(f"  - `{fname}`: {edit['description']}")

        # Notes
        notes = self._state["notes"][-3:]
        if notes:
            parts.append("Notes:")
            for n in notes:
                parts.append(f"  - {n['content'][:100]}")

        return "\n".join(parts) if len(parts) > 1 else ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _touch(self) -> None:
        self._state["last_updated"] = datetime.now(timezone.utc).isoformat()

    def reset(self) -> None:
        """重置工作记忆（开始新的写作任务）。"""
        self._state = {
            "current_file": "",
            "current_section": "",
            "current_line": 0,
            "goal_stack": [],
            "notes": [],
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        self._recent_edits = []
        self._save()
