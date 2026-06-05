"""
MCP Plugin System — late-bound external tool discovery.

MCP (Model Context Protocol) servers are connected at runtime.  Their
tools are discovered and merged into the agent's tool pool with
prefixed names: mcp__{server}__{tool}.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import re
from typing import Callable

_DISALLOWED_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


def normalize_mcp_name(name: str) -> str:
    """Replace non [a-zA-Z0-9_-] characters with underscore."""
    return _DISALLOWED_CHARS.sub("_", name)


class MCPClient:
    """
    Represents a connected MCP server with discovered tools.

    Usage::

        client = MCPClient("zotero")
        client.register(
            [{"name": "search", "description": "Search library", ...}],
            {"search": lambda query: "results..."},
        )
        client.call_tool("search", query="transformer")
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.tools: list[dict] = []
        self._handlers: dict[str, Callable] = {}

    def register(
        self,
        tool_defs: list[dict],
        handlers: dict[str, Callable],
    ) -> None:
        self.tools = tool_defs
        self._handlers = handlers

    def call_tool(self, tool_name: str, args: dict) -> str:
        handler = self._handlers.get(tool_name)
        if not handler:
            return f"MCP error: unknown tool '{tool_name}'"
        try:
            return str(handler(**args))
        except Exception as exc:
            return f"MCP error: {exc}"


class MCPManager:
    """
    Registry of connected MCP servers with tool-pool merging.

    Usage::

        mgr = MCPManager()
        mgr.connect("zotero", client)
        tools, handlers = mgr.assemble_tool_pool(base_tools, base_handlers)
    """

    def __init__(self) -> None:
        self._clients: dict[str, MCPClient] = {}

    @property
    def server_names(self) -> list[str]:
        return list(self._clients.keys())

    def connect(self, name: str, client: MCPClient) -> str:
        if name in self._clients:
            return f"MCP server '{name}' already connected"
        self._clients[name] = client
        tool_names = [t["name"] for t in client.tools]
        return f"Connected to MCP server '{name}'. " f"Discovered {len(client.tools)} tools: {', '.join(tool_names)}"

    def disconnect(self, name: str) -> str:
        if name not in self._clients:
            return f"MCP server '{name}' not connected"
        del self._clients[name]
        return f"Disconnected MCP server '{name}'"

    def assemble_tool_pool(
        self,
        base_tools: list[dict],
        base_handlers: dict[str, Callable],
    ) -> tuple[list[dict], dict[str, Callable]]:
        """
        Merge base tools with all connected MCP server tools.

        MCP tools are prefixed: mcp__{normalized_server}__{normalized_tool}.
        """
        tools = list(base_tools)
        handlers = dict(base_handlers)

        for server_name, client in self._clients.items():
            safe_server = normalize_mcp_name(server_name)
            for tool_def in client.tools:
                safe_tool = normalize_mcp_name(tool_def["name"])
                prefixed = f"mcp__{safe_server}__{safe_tool}"
                tools.append(
                    {
                        "name": prefixed,
                        "description": tool_def.get("description", ""),
                        "input_schema": tool_def.get("inputSchema", {}),
                    }
                )
                # Capture client and tool name in closure
                handlers[prefixed] = _make_mcp_handler(client, tool_def["name"])

        return tools, handlers


def _make_mcp_handler(client: MCPClient, tool_name: str) -> Callable:
    """Create a closure that routes to the correct MCP client + tool."""
    return lambda **kw: client.call_tool(tool_name, kw)
