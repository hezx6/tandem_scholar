"""
MCP Plugin System — late-bound external tool discovery.

MCP (Model Context Protocol) servers are connected at runtime.  Their
tools are discovered and merged into the agent's tool pool with
prefixed names: mcp__{server}__{tool}.

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from typing import Callable

from mcp import ClientSession, StdioServerParameters, stdio_client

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


class MCPStdioClient(MCPClient):
    """
    MCP client that spawns a real MCP server as a stdio subprocess.

    The server process (e.g. ``uvx zotero-mcp@latest``) runs in a background
    thread with its own event loop; tools are discovered via ``list_tools``
    and calls are bridged from the (sync) agent tool pool with
    ``run_coroutine_threadsafe``.
    """

    def __init__(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        connect_timeout: float = 30.0,
        call_timeout: float = 120.0,
        max_retries: int = 2,
        retry_delay: float = 1.0,
    ) -> None:
        super().__init__(name)
        self.command = command
        self.args = args or []
        self._env = env or {}
        self._cwd = cwd
        self._connect_timeout = connect_timeout
        self._call_timeout = call_timeout
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._ready = threading.Event()
        self._closed = False
        self._startup_error: str | None = None

    # -- lifecycle ------------------------------------------------------
    def start(self) -> str:
        """Spawn the server subprocess, connect, and discover tools."""
        if self._thread and self._thread.is_alive():
            return f"MCP server '{self.name}' already connected"
        self._closed = False
        self._startup_error = None
        self._ready.clear()
        self._thread = threading.Thread(target=self._thread_main, name=f"mcp-{self.name}", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=self._connect_timeout):
            return f"MCP server '{self.name}': connection timed out after {self._connect_timeout}s"
        if self._startup_error:
            return f"MCP server '{self.name}' failed: {self._startup_error}"
        names = [t["name"] for t in self.tools]
        return f"Connected to MCP server '{self.name}'. " f"Discovered {len(self.tools)} tools: {', '.join(names)}"

    def stop(self) -> str:
        """Ask the serving loop to exit; the stdio subprocess is torn down."""
        if not self._thread or not self._thread.is_alive():
            return f"MCP server '{self.name}' not running"
        self._closed = True
        self._thread.join(timeout=5)
        return f"Stopped MCP server '{self.name}'"

    # -- overrides ------------------------------------------------------
    def call_tool(self, tool_name: str, args: dict) -> str:
        """Call an MCP tool, automatically retrying transient failures.

        Some MCP servers (e.g. zotero-mcp over pyzotero) hit transient
        HTTP read timeouts on their first call. Only retry on retryable
        errors (timeouts / connection issues), never on business errors
        such as invalid API keys.
        """
        if self._session is None or self._loop is None or self._loop.is_closed():
            return f"MCP error: server '{self.name}' not connected"
        last_err = f"MCP error: unknown failure calling '{tool_name}'"
        for attempt in range(self._max_retries + 1):
            if attempt:
                time.sleep(self._retry_delay * attempt)
            try:
                future = asyncio.run_coroutine_threadsafe(self._call_tool_async(tool_name, args or {}), self._loop)
                result = future.result(timeout=self._call_timeout)
            except Exception as exc:
                last_err = f"MCP error: {exc}"
                if self._is_retryable(str(exc)):
                    continue
                return last_err
            if not self._is_retryable(result):
                return result
            last_err = result
        return last_err

    # -- internals ------------------------------------------------------
    @staticmethod
    def _is_retryable(text: str) -> bool:
        """True if the error looks transient (timeout / connection) rather
        than a hard business error."""
        lowered = text.lower()
        markers = (
            "timed out",
            "timeout",
            "connection reset",
            "connection refused",
            "temporarily unavailable",
            "econnreset",
            "econnrefused",
        )
        return any(m in lowered for m in markers)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except Exception as exc:
            self._startup_error = f"{type(exc).__name__}: {exc}"
            print(f"\033[31m[mcp:{self.name}] {self._startup_error}\033[0m")
            self._ready.set()
        finally:
            try:
                loop.close()
            except Exception:
                pass

    async def _serve(self) -> None:
        # Merge our extra env vars on top of the inherited environment.
        merged_env = None
        if self._env:
            merged_env = {**os.environ, **self._env}
        params = StdioServerParameters(command=self.command, args=self.args, env=merged_env, cwd=self._cwd)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                tools_res = await session.list_tools()
                self.tools = [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "inputSchema": getattr(t, "inputSchema", {}) or {},
                    }
                    for t in tools_res.tools
                ]
                self._ready.set()
                # Keep the session alive until stop() is requested.
                while not self._closed:
                    await asyncio.sleep(0.5)

    async def _call_tool_async(self, tool_name: str, args: dict) -> str:
        result = await self._session.call_tool(tool_name, arguments=args)
        if getattr(result, "isError", False):
            text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
            return f"MCP error from '{tool_name}': {text or result}"
        chunks = []
        for c in result.content:
            if getattr(c, "type", "") == "text":
                chunks.append(c.text)
            else:
                chunks.append(str(c))
        return "\n".join(chunks)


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

    def connect(
        self,
        name: str,
        client: MCPClient,
        allowed_tools: list[str] | None = None,
    ) -> str:
        if name in self._clients:
            return f"MCP server '{name}' already connected"
        if allowed_tools:
            allow = set(allowed_tools)
            client.tools = [t for t in client.tools if t["name"] in allow]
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
