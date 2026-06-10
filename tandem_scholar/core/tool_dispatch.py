"""
Tool Dispatch — register, validate, and route tool calls.

A ToolRegistry wraps the two things every tool needs:
  1. An Anthropic-compatible tool definition (name, description, input_schema)
  2. A handler callable that executes the tool

Derived from: s02_tool_use.py (learn-claude-code)
"""

from __future__ import annotations

from typing import Any, Callable

from tandem_scholar.core.hooks import on_tool_call


class ToolRegistry:
    """
    Registry of tool definitions + handlers.

    Usage::

        registry = ToolRegistry()
        registry.register(
            name="read_file",
            description="Read file contents.",
            parameters={"type": "object", "properties": {
                "path": {"type": "string"}},
                "required": ["path"]},
            handler=lambda path: Path(path).read_text(),
        )

        definitions = registry.definitions   # -> list[dict] for Anthropic API
        result = registry.dispatch("read_file", path="paper.tex")
    """

    def __init__(self):
        self._tools: dict[str, dict] = {}  # name -> definition
        self._handlers: dict[str, Callable] = {}  # name -> callable

    # ------------------------------------------------------------------
    def register(
        self,
        name: str,
        description: str,
        parameters: dict,
        handler: Callable[..., Any],
    ) -> None:
        """Add a tool definition + handler."""
        self._tools[name] = {
            "name": name,
            "description": description,
            "input_schema": parameters,
        }
        self._handlers[name] = handler

    # ------------------------------------------------------------------
    @property
    def definitions(self) -> list[dict]:
        """Return tool definitions ready for the Anthropic API."""
        return list(self._tools.values())

    @property
    def tool_names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def handler_for(self, name: str) -> Callable | None:
        """Return the handler callable for a tool, or None."""
        return self._handlers.get(name)

    # ------------------------------------------------------------------
    def dispatch(self, name: str, **inputs) -> str:
        """
        Execute a tool by name.

        Returns the handler's result as a string, or an error message
        if the tool is unknown or the handler raises.
        """
        on_tool_call(name, inputs)
        handler = self._handlers.get(name)
        if handler is None:
            return f"Unknown tool: {name}"
        try:
            return str(handler(**inputs))
        except Exception as exc:
            return f"Tool error ({name}): {exc}"

    # ------------------------------------------------------------------
    def merge(self, other: ToolRegistry) -> None:
        """Absorb another registry's tools. Logs a warning on name conflicts."""
        conflicts = set(self._tools.keys()) & set(other._tools.keys())
        if conflicts:
            import logging

            logger = logging.getLogger("tandem_scholar")
            logger.warning(
                "Tool name conflict(s) during merge — overwriting: %s",
                ", ".join(sorted(conflicts)),
            )
        self._tools.update(other._tools)
        self._handlers.update(other._handlers)
