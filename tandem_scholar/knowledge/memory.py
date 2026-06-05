"""
Memory System — persistent cross-session knowledge.

A lightweight file-backed memory indexed by MEMORY.md in .memory/.
The agent reads memories each turn and can write/append via tools.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

from pathlib import Path

from tandem_scholar.config import MEMORY_DIR, MEMORY_INDEX


class MemoryManager:
    """
    Read/write persistent memory from .memory/MEMORY.md.

    The first 2000 characters are injected into the system prompt each
    turn.  The agent can update memories via the memory tool.
    """

    def __init__(self, memory_dir: Path | None = None) -> None:
        self.dir = memory_dir or MEMORY_DIR
        self.index = memory_dir / "MEMORY.md" if memory_dir else MEMORY_INDEX
        self.dir.mkdir(parents=True, exist_ok=True)
        if not self.index.exists():
            self.index.write_text("# Tandem Scholar Memory\n\n" "This file persists across sessions.  The agent reads it " "each turn and can update it via the memory tool.\n\n")

    # ------------------------------------------------------------------
    def read(self, max_chars: int = 2000) -> str:
        """Return the current memory contents (truncated)."""
        if not self.index.exists():
            return ""
        return self.index.read_text()[:max_chars]

    # ------------------------------------------------------------------
    def write(self, content: str) -> str:
        """Overwrite the memory file."""
        self.index.write_text(content)
        return f"Memory updated ({len(content)} chars)"

    # ------------------------------------------------------------------
    def append(self, text: str) -> str:
        """Append a line to the memory file."""
        with open(self.index, "a") as fh:
            fh.write(f"\n{text}\n")
        return f"Appended to memory ({len(text)} chars)"

    # ------------------------------------------------------------------
    def context_section(self) -> str:
        """Return the memory section for system-prompt injection."""
        memories = self.read()
        if not memories.strip():
            return ""
        return f"Relevant memories:\n{memories}"
