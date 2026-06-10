"""
experiential.py — 经验记忆（写作案例 + 策略 + 技能 + 会话记忆）

融合了原 knowledge/memory.py（MEMORY.md 会话记忆）和 skill_loader.py 的概念，提供：
  - 写作案例库：自动记录 Agent 行为（意图→行动→结果）+ 手动模板
  - 策略记忆：写作启发式规则、审稿经验
  - 技能索引：关联 skills/ 目录的技能
  - 会话记忆：跨会话持久化的 MEMORY.md 文本记忆

存储方式：
  - 案例和策略存储在 .memory/experiential.json
  - 会话记忆存储在 .memory/MEMORY.md
  - 支持基于关键词的混合检索
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tandem_scholar.config import MEMORY_DIR, MEMORY_INDEX


class ExperientialMemory:
    """
    经验记忆系统：案例库 + 策略库 + 技能索引。

    Usage::

        em = ExperientialMemory()
        em.record_case(intent="写 Related Work", action="search_entity+retrieve_chunks",
                       outcome="成功生成 3 段对比", context={"paper": "DistServe"})
        cases = em.find_similar_cases("写 literature review")
        em.add_strategy("写对比时，先列表格再写段落")
        ctx = em.context_section()
    """

    def __init__(self, storage_path: Path | None = None) -> None:
        self.storage_path = storage_path or MEMORY_DIR / "experiential.json"
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict = self._load()
        self._ensure_structure()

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
        self.storage_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))

    def _ensure_structure(self) -> None:
        """确保数据结构完整。"""
        self._data.setdefault("cases", [])
        self._data.setdefault("strategies", [])
        self._data.setdefault("skill_index", {})
        self._data.setdefault("stats", {"total_cases": 0, "total_strategies": 0})

    # ------------------------------------------------------------------
    # 案例管理
    # ------------------------------------------------------------------
    def record_case(
        self,
        intent: str,
        action: str,
        outcome: str,
        context: dict | None = None,
        tags: list[str] | None = None,
    ) -> str:
        """
        自动记录一个写作案例。

        Parameters
        ----------
        intent : str
            用户/Agent 的意图（如 "写 Related Work 段落"）。
        action : str
            采取的行动（如 "search_entity → retrieve_chunks → write"）。
        outcome : str
            结果（成功/失败 + 简要说明）。
        context : dict | None
            上下文（论文 ID、章节等）。
        tags : list[str] | None
            标签（如 ["literature-review", "comparison"]）。
        """
        case = {
            "id": str(uuid.uuid4())[:8],
            "intent": intent,
            "action": action,
            "outcome": outcome,
            "context": context or {},
            "tags": tags or [],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "source": "auto",  # auto | manual
        }
        self._data["cases"].append(case)
        self._data["stats"]["total_cases"] = len(self._data["cases"])

        # Keep only last 200 cases
        if len(self._data["cases"]) > 200:
            self._data["cases"] = self._data["cases"][-200:]

        self._save()
        return case["id"]

    def add_manual_case(
        self,
        title: str,
        description: str,
        template: str = "",
        tags: list[str] | None = None,
    ) -> str:
        """
        手动添加一个写作模板/案例。

        Parameters
        ----------
        title : str
            模板标题（如 "对比段落模板"）。
        description : str
            适用场景描述。
        template : str
            可复用的文本模板。
        tags : list[str] | None
            标签。
        """
        case = {
            "id": str(uuid.uuid4())[:8],
            "title": title,
            "description": description,
            "template": template,
            "tags": tags or [],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "source": "manual",
        }
        # Manual cases stored alongside auto cases but with different structure
        self._data["cases"].append(case)
        self._data["stats"]["total_cases"] = len(self._data["cases"])
        self._save()
        return case["id"]

    # ------------------------------------------------------------------
    # 案例检索
    # ------------------------------------------------------------------
    def find_similar_cases(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
    ) -> list[dict]:
        """
        基于关键词匹配查找相似案例。

        简单的 TF-like 匹配：对 query 分词后在案例的 intent/tags/description
        中查找。未来可升级为向量检索。
        """
        query_terms = set(query.lower().split())

        scored: list[tuple[float, dict]] = []
        for case in self._data["cases"]:
            if source and case.get("source") != source:
                continue

            # Build searchable text
            searchable = " ".join(
                [
                    case.get("intent", ""),
                    case.get("action", ""),
                    case.get("outcome", ""),
                    case.get("title", ""),
                    case.get("description", ""),
                    " ".join(case.get("tags", [])),
                ]
            ).lower()

            # Score: term frequency
            score = sum(1 for t in query_terms if t in searchable)
            if score > 0:
                scored.append((score, case))

        # Sort by score desc
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]

    def list_cases(self, source: str | None = None, tag: str | None = None, limit: int = 20) -> list[dict]:
        """列出案例，支持过滤。"""
        result = []
        for case in self._data["cases"]:
            if source and case.get("source") != source:
                continue
            if tag and tag not in case.get("tags", []):
                continue
            result.append(case)
            if len(result) >= limit:
                break
        return result

    # ------------------------------------------------------------------
    # 策略管理
    # ------------------------------------------------------------------
    def add_strategy(self, rule: str, category: str = "general", priority: int = 0) -> str:
        """
        添加一条写作策略/启发式规则。

        Parameters
        ----------
        rule : str
            策略描述（如 "对比两个方法时，先建表格再展开"）。
        category : str
            分类（"structure", "citation", "hedging", "comparison", "general"）。
        priority : int
            优先级（越高越重要）。
        """
        strategy = {
            "id": str(uuid.uuid4())[:8],
            "rule": rule,
            "category": category,
            "priority": priority,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._data["strategies"].append(strategy)
        self._data["stats"]["total_strategies"] = len(self._data["strategies"])

        # Keep sorted by priority
        self._data["strategies"].sort(key=lambda s: s["priority"], reverse=True)
        self._save()
        return strategy["id"]

    def get_strategies(self, category: str | None = None) -> list[dict]:
        """获取策略列表。"""
        if category:
            return [s for s in self._data["strategies"] if s["category"] == category]
        return self._data["strategies"]

    # ------------------------------------------------------------------
    # 技能索引
    # ------------------------------------------------------------------
    def index_skills(self, skills_dir: Path | None = None) -> str:
        """
        从 skills/ 目录索引所有可用技能。
        将技能名称和描述存入 skill_index。
        """
        if skills_dir is None:
            from tandem_scholar.config import SKILLS_DIR

            skills_dir = SKILLS_DIR

        if not skills_dir.exists():
            return "Skills directory not found."

        try:
            from tandem_scholar.core.skill_loader import SkillLoader

            loader = SkillLoader(skills_dir)
            for name, skill in loader.skills.items():
                self._data["skill_index"][name] = {
                    "description": skill["meta"].get("description", ""),
                    "path": skill["path"],
                }
            self._save()
            return f"Indexed {len(loader.skills)} skills."
        except Exception as e:
            return f"Skill indexing failed: {e}"

    def get_skill_info(self, name: str) -> dict | None:
        """获取单个技能的元信息。"""
        return self._data["skill_index"].get(name)

    def list_skills(self) -> dict[str, str]:
        """列出所有已索引技能的 {name: description}。"""
        return {name: info["description"] for name, info in self._data["skill_index"].items()}

    # ------------------------------------------------------------------
    # 会话记忆 (MEMORY.md) — 从原 knowledge/memory.py 合并
    # ------------------------------------------------------------------
    def _get_memory_md_path(self) -> Path:
        return MEMORY_INDEX

    def read_conversation_memory(self, max_chars: int = 2000) -> str:
        """读取跨会话持久化记忆。"""
        path = self._get_memory_md_path()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Tandem Scholar Memory\n\n" "This file persists across sessions.\n\n")
        return path.read_text()[:max_chars]

    def write_conversation_memory(self, content: str) -> str:
        """覆写 MEMORY.md。"""
        path = self._get_memory_md_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return f"Memory updated ({len(content)} chars)"

    def append_conversation_memory(self, text: str) -> str:
        """追加一行到 MEMORY.md。"""
        path = self._get_memory_md_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(f"\n{text}\n")
        return f"Appended to memory ({len(text)} chars)"

    # ------------------------------------------------------------------
    # System-prompt injection
    # ------------------------------------------------------------------
    def context_section(self, max_strategies: int = 5) -> str:
        """
        返回经验记忆的精简摘要，用于 system prompt。

        包含：会话记忆、最近案例数、关键策略。
        """
        parts: list[str] = []

        # Conversation memory (MEMORY.md) — always shown first
        conv_mem = self.read_conversation_memory()
        if conv_mem.strip():
            parts.append(f"## Conversation Memory\n{conv_mem}")

        # Stats
        auto_cases = sum(1 for c in self._data["cases"] if c.get("source") == "auto")
        manual_cases = sum(1 for c in self._data["cases"] if c.get("source") == "manual")
        parts.append(f"## Experiential Memory\n" f"Cases: {auto_cases} auto + {manual_cases} manual | " f"Strategies: {len(self._data['strategies'])} | " f"Skills indexed: {len(self._data['skill_index'])}")

        # Top strategies
        top_strategies = self._data["strategies"][:max_strategies]
        if top_strategies:
            parts.append("\n### Key Writing Strategies")
            for s in top_strategies:
                parts.append(f"- [{s['category']}] {s['rule']}")

        return "\n".join(parts)

    @property
    def stats(self) -> dict:
        return self._data["stats"]
