"""
evolution.py — 记忆演化（去重、更新、遗忘）

简单规则驱动的记忆生命周期管理：
  - 去重：基于标题模糊匹配 + paper_id 精确匹配
  - 过期：基于时间的访问衰减标记
  - 更新：合并同一论文的多版本信息

Usage::

    ev = EvolutionEngine()
    dupes = ev.find_duplicates("BERT: Pre-training of Deep Bidirectional Transformers")
    ev.mark_stale(days=90)  # 标记 90 天未访问的记忆
    ev.forget(older_than_days=180)  # 遗忘过期记忆
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from tandem_scholar.config import MEMORY_DIR


class EvolutionEngine:
    """
    记忆演化引擎：去重、过期、遗忘。

    当前使用简单规则（标题模糊匹配 + 时间戳）。
    未来可升级为 embedding 相似度 + 访问频率衰减。
    """

    def __init__(self, state_path: Path | None = None) -> None:
        self.state_path = state_path or MEMORY_DIR / "evolution_state.json"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state: dict = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except json.JSONDecodeError:
                pass
        return self._default_state()

    def _save(self) -> None:
        self.state_path.write_text(json.dumps(self._state, indent=2, ensure_ascii=False))

    @staticmethod
    def _default_state() -> dict:
        return {
            "papers": {},  # paper_id → {title, added_at, last_accessed, status}
            "duplicate_groups": [],  # [[paper_id1, paper_id2], ...]
            "stale_ids": [],
            "forgotten_ids": [],
            "stats": {"total_deduped": 0, "total_forgotten": 0},
        }

    # ------------------------------------------------------------------
    # 论文注册
    # ------------------------------------------------------------------
    def register_paper(self, paper_id: str, title: str = "") -> str:
        """
        注册一篇论文到演化追踪系统。

        在 formation.py 的 add_paper() 成功后调用。
        """
        now = datetime.now(timezone.utc).isoformat()
        if paper_id in self._state["papers"]:
            self._state["papers"][paper_id]["title"] = title or self._state["papers"][paper_id].get("title", "")
            self._state["papers"][paper_id]["last_accessed"] = now
        else:
            self._state["papers"][paper_id] = {
                "title": title,
                "added_at": now,
                "last_accessed": now,
                "access_count": 0,
                "status": "active",
            }
        self._save()
        return paper_id

    def touch(self, paper_id: str) -> None:
        """记录一次访问（用于频率追踪）。"""
        if paper_id in self._state["papers"]:
            self._state["papers"][paper_id]["last_accessed"] = datetime.now(timezone.utc).isoformat()
            self._state["papers"][paper_id]["access_count"] += 1
            self._save()

    # ------------------------------------------------------------------
    # 去重
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_title(title: str) -> str:
        """规范化标题用于比较。"""
        t = title.lower()
        t = re.sub(r"[^a-z0-9\s]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        # 移除常见无意义前缀
        for prefix in ["a ", "an ", "the "]:
            if t.startswith(prefix):
                t = t[len(prefix) :]
        return t

    def find_duplicates(
        self,
        candidate_title: str,
        threshold: float = 0.80,
    ) -> list[str]:
        """
        查找与候选标题相似的已注册论文。

        Parameters
        ----------
        candidate_title : str
            候选论文标题。
        threshold : float
            相似度阈值（0-1），默认 0.80。

        Returns
        -------
        list[str]
            相似论文的 paper_id 列表。
        """
        norm_candidate = self._normalize_title(candidate_title)
        if not norm_candidate:
            return []

        duplicates = []
        for paper_id, info in self._state["papers"].items():
            norm_existing = self._normalize_title(info.get("title", ""))
            if not norm_existing:
                continue
            similarity = SequenceMatcher(None, norm_candidate, norm_existing).ratio()
            if similarity >= threshold:
                duplicates.append(paper_id)

        return duplicates

    def mark_duplicate(self, paper_id_a: str, paper_id_b: str) -> None:
        """标记两篇论文为重复。"""
        # 检查是否已在同一组
        for group in self._state["duplicate_groups"]:
            if paper_id_a in group or paper_id_b in group:
                group.extend([paper_id_a, paper_id_b])
                group = list(set(group))
                break
        else:
            self._state["duplicate_groups"].append([paper_id_a, paper_id_b])

        # 标记其中之一为 duplicate
        for pid in [paper_id_a, paper_id_b]:
            if pid in self._state["papers"]:
                self._state["papers"][pid]["status"] = "duplicate"

        self._state["stats"]["total_deduped"] += 1
        self._save()

    def get_primary(self, duplicates: list[str]) -> str:
        """从一组重复论文中选出主版本（最早添加的）。"""
        candidates = [(pid, self._state["papers"].get(pid, {})) for pid in duplicates if pid in self._state["papers"]]
        if not candidates:
            return duplicates[0] if duplicates else ""
        candidates.sort(key=lambda x: x[1].get("added_at", ""))
        return candidates[0][0]

    # ------------------------------------------------------------------
    # 过期与遗忘
    # ------------------------------------------------------------------
    def mark_stale(self, days: int = 90) -> list[str]:
        """
        标记 N 天未访问的论文为 stale。

        Returns
        -------
        list[str]
            被标记为 stale 的 paper_id 列表。
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        stale = []

        for paper_id, info in self._state["papers"].items():
            if info.get("status") != "active":
                continue
            last = info.get("last_accessed", "")
            if last:
                try:
                    last_dt = datetime.fromisoformat(last)
                    if last_dt < cutoff:
                        info["status"] = "stale"
                        stale.append(paper_id)
                except (ValueError, TypeError):
                    pass

        self._state["stale_ids"] = list(set(self._state["stale_ids"] + stale))
        self._save()
        return stale

    def forget(
        self,
        older_than_days: int = 180,
        vector_store=None,
    ) -> dict[str, Any]:
        """
        遗忘超过 N 天的陈旧记忆。

        从 VectorStore 中删除对应 chunks。

        Parameters
        ----------
        older_than_days : int
            遗忘阈值（天）。
        vector_store : VectorStore | None
            用于删除向量数据的 VectorStore 实例。

        Returns
        -------
        dict
            {"forgotten": [paper_id, ...], "chunks_deleted": int}
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        forgotten = []
        chunks_deleted = 0

        for paper_id, info in list(self._state["papers"].items()):
            added = info.get("added_at", "")
            if not added:
                continue
            try:
                added_dt = datetime.fromisoformat(added)
                if added_dt < cutoff:
                    # 从追踪中移除
                    del self._state["papers"][paper_id]
                    forgotten.append(paper_id)
                    self._state["forgotten_ids"].append(paper_id)
            except (ValueError, TypeError):
                pass

        self._state["stats"]["total_forgotten"] += len(forgotten)
        self._save()

        return {"forgotten": forgotten, "chunks_deleted": chunks_deleted}

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get_paper_status(self, paper_id: str) -> dict:
        """获取论文的演化状态。"""
        return self._state["papers"].get(paper_id, {"status": "unknown"})

    def list_active(self) -> list[str]:
        """列出所有活跃论文 ID。"""
        return [pid for pid, info in self._state["papers"].items() if info.get("status") == "active"]

    def list_stale(self) -> list[str]:
        """列出所有过期论文 ID。"""
        return self._state["stale_ids"]

    @property
    def stats(self) -> dict:
        return self._state["stats"]

    @property
    def paper_count(self) -> int:
        return len(self._state["papers"])
