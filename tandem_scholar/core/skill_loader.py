"""
Skill Loader — on-demand domain knowledge injection.

Two-layer design to avoid bloating the system prompt:

  Layer 1 (cheap):   skill names + descriptions in system prompt
  Layer 2 (on demand): full skill body returned in tool_result

Skills live in skills/{name}/SKILL.md with YAML frontmatter:

    ---
    name: paper-structure
    description: IMRaD structure and argument-flow patterns
    ---
    # Paper Structure Skill
    ... full body ...

Derived from: s05_skill_loading.py (learn-claude-code)
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from tandem_scholar.config import SKILLS_DIR


class SkillLoader:
    """
    Scans skills/ for SKILL.md files and serves them on demand.

    Usage::

        loader = SkillLoader()
        print(loader.descriptions)   # Layer 1 — for system prompt
        body = loader.load("paper-structure")  # Layer 2 — on tool call
    """

    def __init__(self, skills_dir: Path | None = None) -> None:
        self.skills_dir = skills_dir or SKILLS_DIR
        self.skills: dict[str, dict] = {}
        self._load_all()

    # ------------------------------------------------------------------
    def _load_all(self) -> None:
        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.rglob("SKILL.md")):
            text = f.read_text()
            meta, body = self._parse_frontmatter(text)
            name = meta.get("name", f.parent.name)
            self.skills[name] = {
                "meta": meta,
                "body": body,
                "path": str(f),
            }

    @staticmethod
    def _parse_frontmatter(text: str) -> tuple[dict, str]:
        """Parse YAML frontmatter between --- delimiters."""
        match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
        if not match:
            return {}, text
        try:
            meta = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError:
            meta = {}
        return meta, match.group(2).strip()

    # ------------------------------------------------------------------
    @property
    def descriptions(self) -> str:
        """Layer 1: short descriptions for the system prompt."""
        if not self.skills:
            return "(no skills available)"
        lines = []
        for name, skill in self.skills.items():
            desc = skill["meta"].get("description", "No description")
            # Truncate multi-line descriptions to first line, max 100 chars
            first_line = desc.split("\n")[0].strip()
            if len(first_line) > 100:
                first_line = first_line[:97] + "..."
            lines.append(f"  - {name}: {first_line}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def load(self, name: str) -> str:
        """Layer 2: full skill body returned in tool_result."""
        skill = self.skills.get(name)
        if not skill:
            available = ", ".join(sorted(self.skills.keys()))
            return f"Error: Unknown skill '{name}'. Available: {available}"
        return f"<skill name=\"{name}\">\n{skill['body']}\n</skill>"

    # ------------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.skills
