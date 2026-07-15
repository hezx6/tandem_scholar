"""
Model Router — adaptive local/cloud model selection with smart routing.

Architecture:
                    User Input
                        │
                        ▼
               ┌─────────────────┐
               │   ModelRouter    │  ← local model decides
               │   .route()       │
               └────────┬────────┘
                        │
             ┌──────────┴──────────┐
             ▼                     ▼
     ┌──────────────┐    ┌──────────────────┐
     │ Local Model   │    │  Cloud API        │
     │ (OpenAI SDK)  │    │  (Anthropic SDK)  │
     └──────────────┘    └──────────────────┘
             │                     │
             └──────────┬──────────┘
                        ▼
                 Agent Loop
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI, AsyncOpenAI

from tandem_scholar.config import (
    CLOUD_BASE_URL,
    CLOUD_API_KEY,
    CLOUD_MODEL,
    LOCAL_BASE_URL,
    LOCAL_MODEL,
    LOCAL_API_KEY,
    LOCAL_TEMPERATURE,
    LOCAL_TOP_P,
    LOCAL_TOP_K,
    LOGS_DIR,
)

# ---------------------------------------------------------------------------
# Log file helper — write debug logs to disk with timestamped filenames
# ---------------------------------------------------------------------------
_LOG_DIR = LOGS_DIR
_TIMESTAMP_CACHE: list[str] = [""]  # set once per session
_ROUND_COUNTER: list[int] = [0]  # incremented each _debug_input call


def _ensure_log_dir() -> None:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)


def _round_timestamp() -> str:
    """Return a stable timestamp for the current session."""
    if not _TIMESTAMP_CACHE[0]:
        from datetime import datetime

        _TIMESTAMP_CACHE[0] = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return _TIMESTAMP_CACHE[0]


def _log_to_file(content: str) -> None:
    """Append to the single session log file ``logs/{timestamp}.log``.

    All rounds (input + output) go into one file in chronological order.
    """
    _ensure_log_dir()
    ts = _round_timestamp()
    path = _LOG_DIR / f"{ts}.log"
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)
        f.write("\n")


# ---------------------------------------------------------------------------
# Routing decision
# ---------------------------------------------------------------------------
@dataclass
class RouteDecision:
    """Result of a routing decision."""

    provider: str  # "local" | "cloud"
    model: str  # actual model name
    tools_needed: bool = True
    selected_tool: str = ""
    confidence: float = 0.5
    reason: str = ""


@dataclass
class RouterStats:
    """Usage statistics for UI display."""

    local_calls: int = 0
    cloud_calls: int = 0
    local_errors: int = 0
    cloud_errors: int = 0
    last_provider: str = ""
    last_model: str = ""


# ---------------------------------------------------------------------------
# Router prompt — small model judges whether to route to cloud & which tool
# ---------------------------------------------------------------------------
ROUTER_SYSTEM_PROMPT = """You are a routing judge for an AI academic writing agent.
Your job is to decide three things:

1. **model**: Which model should handle this?
   - "local" — for simple reads, grep, editing existing content, basic Q&A
   - "cloud" — for complex reasoning, writing new sections, language analysis, research

2. **tools_needed**: Will tools be needed? (true/false)

3. **selected_tool**: If tools are needed, which one is most appropriate?
   Choose from: read_file, write_file, edit_file, grep_search, compile_latex, task_create,
   refresh_memory, search_papers, None

Output ONLY a JSON object with keys:
{"model": "local|cloud", "tools_needed": bool, "selected_tool": "tool_name|None",
 "confidence": 0.0-1.0, "reason": "short reason"}"""


# ---------------------------------------------------------------------------
# Tool-name-based routing shortcuts
# ---------------------------------------------------------------------------
# These tools are always simple enough for local model
_LOCAL_TOOLS = {
    "read_file",
    "grep_search",
    "file_search",
    "glob",
    "list_teammates",
    "task_list",
    "task_get",
    "check_inbox",
    "list_crons",
    "check_background",
    "memory_read",
}

# These tools always need cloud reasoning
_CLOUD_TOOLS = {
    "task",  # subagent spawn
    "task_create",  # requires understanding paper structure
    "search_papers",
    "compile_latex",
    "spawn_teammate",
    "broadcast",
}


# ---------------------------------------------------------------------------
# DEBUG helpers — log model input / output for troubleshooting
# ---------------------------------------------------------------------------
# ANSI escape codes for terminal colors
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_GREEN = "\033[32m"
_MAGENTA = "\033[35m"
_RED = "\033[31m"
_DIM = "\033[2m"
_RESET = "\033[0m"
_SEP = "━" * 70


def _debug_input(openai_kwargs: dict) -> None:
    """Log a compact summary of what is sent to the LLM."""
    msgs = openai_kwargs.get("messages", [])
    tools = openai_kwargs.get("tools", [])

    # ── Full dump for file log ──
    _ROUND_COUNTER[0] += 1
    round_num = _ROUND_COUNTER[0]
    full_dump = json.dumps(openai_kwargs, indent=2, ensure_ascii=False, default=str)
    _log_to_file(f"\n{'='*60}\n[Round {round_num} INPUT]\n{'='*60}\n{full_dump}")

    # ── Compact summary for console ──

    lines = [f"{_GREEN}{_SEP}{_RESET}"]

    lines.append(f"{_GREEN}{_BOLD} === LLM  INPUT === {_RESET}")
    lines.append(f"  {_BOLD}messages:{_RESET}   {len(msgs)} total")
    for i, m in enumerate(msgs):
        role = m.get("role", "?")
        content = m.get("content", "")
        tool_calls = m.get("tool_calls")
        role_color = {"system": _MAGENTA, "user": _GREEN, "assistant": _YELLOW, "tool": _DIM}.get(role, "")
        if isinstance(content, str):
            preview = content[:120].replace("\n", "\\n")
            if len(content) > 120:
                preview += f"... ({len(content)} chars)"
        elif content is None and tool_calls:
            preview = f"[tool_calls: {len(tool_calls)} call(s)]"
        else:
            preview = str(type(content).__name__)
        # Always show tool_calls if present (even when content is a string)
        if tool_calls:
            tc_names = ", ".join(tc["function"]["name"] for tc in tool_calls)
            preview += f"  🔧 [{tc_names}]"
        lines.append(f"    [{i}] {role_color}{role}{_RESET}: {preview}")

    tool_names = ", ".join(t["function"]["name"] for t in tools) if tools else "(none)"
    lines.append(f"  {_BOLD}tools:{_RESET}      {len(tools)} → {tool_names}")
    lines.append(f"{_CYAN}{_BOLD}{_SEP}{_RESET}")
    print("\n".join(lines))


def _debug_output(
    accumulated_text: list[str],
    tool_call_map: dict,
    stop_reason: str,
) -> None:
    """Log what the LLM returned after the stream is exhausted."""
    full_text = "".join(accumulated_text)

    # ── Full dump for file log ──
    round_num = _ROUND_COUNTER[0]
    output_dump = {
        "stop_reason": stop_reason,
        "text": full_text,
        "tool_calls": [
            {
                "id": entry["id"],
                "name": entry["name"],
                "arguments": entry["arguments"],
            }
            for idx in sorted(tool_call_map.keys())
            for entry in [tool_call_map[idx]]
        ],
    }
    _log_to_file(f"\n{'='*60}\n[Round {round_num} OUTPUT]\n{'='*60}\n{json.dumps(output_dump, indent=2, ensure_ascii=False)}")

    # ── Compact summary for console ──

    # Build tool-call summary from the accumulated map
    tool_summary: list[str] = []
    for idx in sorted(tool_call_map.keys()):
        entry = tool_call_map[idx]
        try:
            args = json.loads(entry["arguments"])
        except json.JSONDecodeError:
            args = entry["arguments"]
        tool_summary.append(f"    [{idx}] {entry['name']}({json.dumps(args, ensure_ascii=False)[:200]})")

    # Color the stop_reason
    reason_color = _GREEN if stop_reason == "end_turn" else (_YELLOW if stop_reason == "tool_use" else _RED)

    lines = [f"{_YELLOW}{_SEP}{_RESET}"]
    lines.append(f"{_YELLOW}{_BOLD} === LLM  OUTPUT === {_RESET}")
    lines.append(f"  {_BOLD}stop_reason:{_RESET} {reason_color}{stop_reason}{_RESET}")
    lines.append(f"  {_BOLD}text length:{_RESET} {len(full_text)} chars")
    lines.append(f"  {_BOLD}raw text:{_RESET}    {repr(full_text[:500])}{'...(truncated)' if len(full_text) > 500 else ''}")
    lines.append(f"  {_BOLD}tool_calls:{_RESET}  {len(tool_call_map)} call(s)")
    if tool_summary:
        lines.extend(tool_summary)
    else:
        lines.append(f"    {_DIM}(none){_RESET}")
    lines.append(f"{_YELLOW}{_BOLD}{_SEP}{_RESET}")
    print("\n".join(lines))


class StreamResult:
    """
    Iterable wrapper around a streaming LLM response.

    Yields text chunks for real-time frontend display.  After the generator
    is exhausted, ``.tool_calls`` and ``.stop_reason`` are available.

    Supports both sync (``for chunk in result``) and async
    (``async for chunk in result``) iteration.

    Attributes
    ----------
    tool_calls : list[dict]
        Collected tool calls, each with ``id``, ``name``, ``input`` keys.
        Only populated after the generator has been fully consumed.
    stop_reason : str
        ``"end_turn"``, ``"tool_use"``, or ``"max_tokens"``.
    """

    __slots__ = ("_agen", "_tool_call_map", "_stop_reason_holder")

    def __init__(self, agen, tool_call_map: dict, stop_reason_holder: list):
        self._agen = agen
        self._tool_call_map = tool_call_map
        self._stop_reason_holder = stop_reason_holder

    @property
    def tool_calls(self) -> list[dict]:
        """Parse accumulated tool call deltas into structured tool calls."""
        result = []
        for idx in sorted(self._tool_call_map.keys()):
            entry = self._tool_call_map[idx]
            try:
                args = json.loads(entry["arguments"])
            except json.JSONDecodeError:
                args = {}
            result.append(
                {
                    "type": "tool_use",
                    "id": entry["id"],
                    "name": entry["name"],
                    "input": args,
                }
            )
        return result

    @property
    def stop_reason(self) -> str:
        return self._stop_reason_holder[0]

    def __aiter__(self):
        return self._agen.__aiter__()

    async def __anext__(self):
        return await self._agen.__anext__()

    def __iter__(self):
        raise RuntimeError("StreamResult must be used with 'async for', not 'for'")

    def __next__(self):
        raise RuntimeError("StreamResult must be used with 'async for', not 'for'")


class ModelRouter:
    """
    Routes between local (OpenAI-compatible) and cloud (Anthropic) models.

    Usage::

        router = ModelRouter()
        decision = router.route(messages, tool_names)
        client, model = router.get_client(decision)
        response = client.messages.create(...)
    """

    def __init__(self) -> None:
        # Cloud client (OpenAI-compatible, e.g. DeepSeek)
        self.cloud_client: Any = None
        self.async_cloud_client: Any = None
        if CLOUD_API_KEY:
            self.cloud_client = OpenAI(
                base_url=CLOUD_BASE_URL,
                api_key=CLOUD_API_KEY,
            )
            self.async_cloud_client = AsyncOpenAI(
                base_url=CLOUD_BASE_URL,
                api_key=CLOUD_API_KEY,
            )

        # Local client (OpenAI-compatible, e.g. vLLM / Ollama)
        self.local_base_url = LOCAL_BASE_URL
        self.local_model = LOCAL_MODEL
        self.local_api_key = LOCAL_API_KEY
        self.local_client: Any = None
        self.async_local_client: Any = None
        if self.local_base_url:
            try:
                self.local_client = OpenAI(
                    base_url=self.local_base_url,
                    api_key=self.local_api_key,
                )
                self.async_local_client = AsyncOpenAI(
                    base_url=self.local_base_url,
                    api_key=self.local_api_key,
                )
            except Exception:
                pass

        self.stats = RouterStats()
        self._last_decision: RouteDecision | None = None

    # ------------------------------------------------------------------
    # 1. 新增：自然语言意图到工具的映射（关键词映射）
    # ------------------------------------------------------------------
    _INTENT_TO_TOOL_MAP = {
        # 读取/查看类 -> 倾向于本地
        "读": "read_file",
        "查看": "read_file",
        "打开": "read_file",
        "显示": "read_file",
        "摘要": "read_file",
        "搜索": "grep_search",
        "找": "grep_search",
        "查找": "grep_search",
        # 写入/编译类 -> 倾向于云端 (根据你的 _CLOUD_TOOLS 规则)
        "写": "write_file",
        "修改": "edit_file",
        "搜索论文": "search_papers",
        "调研": "search_papers",
    }

    # ------------------------------------------------------------------
    @property
    def available(self) -> dict:
        """Which providers are available."""
        return {
            "cloud": self.cloud_client is not None,
            "local": self.local_client is not None,
        }

    @property
    def last_decision(self) -> RouteDecision | None:
        return self._last_decision

    # ------------------------------------------------------------------
    def route(
        self,
        message: str,
        tool_names: list[str] | None = None,
    ) -> RouteDecision:
        """
        Decide which model should handle this message.

        Priority:
        1. 自然语言意图映射
        2. 本地小模型判断
        """
        tools = set(tool_names or [])

        # --- Fast path: 自然语言意图映射 ---
        for keyword, inferred_tool in self._INTENT_TO_TOOL_MAP.items():
            if keyword in message:
                if inferred_tool in _LOCAL_TOOLS:
                    self._last_decision = RouteDecision(provider="local", model=self.local_model, tools_needed=True, selected_tool=inferred_tool, confidence=0.85, reason=f"intent keyword '{keyword}' mapped to local tool")
                    self.stats.local_calls += 1
                    self.stats.last_provider = "local"
                    self.stats.last_model = self.local_model
                    return self._last_decision
                elif inferred_tool in _CLOUD_TOOLS:
                    self._last_decision = RouteDecision(provider="cloud", model=CLOUD_MODEL, tools_needed=True, selected_tool=inferred_tool, confidence=0.85, reason=f"intent keyword '{keyword}' mapped to cloud tool")
                    self.stats.cloud_calls += 1
                    self.stats.last_provider = "cloud"
                    self.stats.last_model = CLOUD_MODEL
                    return self._last_decision

        # --- No fast path → ask local model to judge ---
        result = self._judge_with_local(message, tools)

        if result.provider == "cloud":
            self.stats.cloud_calls += 1
        else:
            self.stats.local_calls += 1

        self._last_decision = result
        return result

    # ------------------------------------------------------------------
    def get_client(self, decision: RouteDecision | None = None):
        """
        Return the appropriate (client, model_name) tuple.

        For cloud → returns (Anthropic client, model_id)
        For local → returns (OpenAI client, model_name)
        """
        dec = decision or self._last_decision
        if dec and dec.provider == "cloud":
            return self.cloud_client, dec.model
        return self.local_client, self.local_model

    # ------------------------------------------------------------------
    @staticmethod
    def _to_openai_messages(messages: list) -> list:
        """
        Convert agent-loop message history (Anthropic-style content blocks
        with 'tool_use'/'tool_result') to OpenAI-native format.

        Idempotent: already-converted OpenAI messages pass through unchanged.
        """
        converted: list = []

        for msg in messages:
            if not isinstance(msg, dict):
                continue

            role = msg.get("role", "")
            content = msg.get("content", "")

            # Already OpenAI-format assistant with tool_calls — pass through
            if role == "assistant" and msg.get("tool_calls"):
                converted.append(
                    {
                        "role": "assistant",
                        "content": content if isinstance(content, str) else None,
                        "tool_calls": msg["tool_calls"],
                    }
                )
                continue

            # Already OpenAI-format tool result — pass through
            if role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", ""),
                        "content": str(content) if content is not None else "",
                    }
                )
                continue

            # Plain string content — pass through
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue

            # Non-list content — stringify
            if not isinstance(content, list):
                converted.append(
                    {
                        "role": role if role else "user",
                        "content": str(content) if content is not None else "",
                    }
                )
                continue

            # Anthropic-style list blocks — convert
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            tool_results: list[dict] = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                t = block.get("type", "")

                if t == "text":
                    text_parts.append(block.get("text", ""))
                elif t == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id", f"call_{len(tool_calls)}"),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        }
                    )
                elif t == "tool_result":
                    tool_results.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": str(block.get("content", "")),
                        }
                    )

            # Assistant with tool_calls + optional text
            if tool_calls or text_parts:
                converted.append(
                    {
                        "role": "assistant",
                        "content": "\n".join(text_parts) if text_parts else None,
                        "tool_calls": tool_calls if tool_calls else None,
                    }
                )

            # Tool result messages (each independent)
            for tr in tool_results:
                converted.append(tr)

            # User message with text but no tool_results: re-add as user
            if role == "user" and text_parts:
                converted.append({"role": "user", "content": "\n".join(text_parts)})

        return converted

    # ------------------------------------------------------------------
    async def create(self, decision: RouteDecision, **kwargs):
        """
        Async unified streaming call — non-blocking, for use in Chainlit.

        Returns a StreamResult that is async-iterable (yields text chunks)
        and exposes .tool_calls (populated after iteration) and .stop_reason.

        Usage::

            result = await router.create(decision, model=..., messages=..., tools=...)
            async for text_chunk in result:
                await msg.stream_token(text_chunk)
            # After iteration, tool_calls and stop_reason are available:
            if result.tool_calls:
                ...  # handle tool calls
        """
        async_client = self.async_cloud_client if decision.provider == "cloud" else self.async_local_client
        if async_client is None:
            raise RuntimeError(f"No async client available for provider '{decision.provider}'")
        model = decision.model

        msgs = kwargs.get("messages", [])
        msgs = self._to_openai_messages(msgs)

        openai_kwargs: dict = {
            "model": model,
            "messages": msgs,
            "stream": True,
            "max_tokens": kwargs.get("max_tokens", 8000),
        }

        # Apply local sampling parameters when routing to local model
        if decision.provider == "local":
            openai_kwargs["temperature"] = LOCAL_TEMPERATURE
            openai_kwargs["top_p"] = LOCAL_TOP_P
            openai_kwargs["extra_body"] = {"top_k": LOCAL_TOP_K}

        system = kwargs.get("system", "")
        if system:
            openai_kwargs["messages"] = [{"role": "system", "content": system}] + openai_kwargs["messages"]

        # Convert Anthropic-style tools to OpenAI format
        tools = kwargs.get("tools", [])
        if tools:
            openai_kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", {}),
                    },
                }
                for t in tools
            ]

        # ── DEBUG: model input ──────────────────────────────────────────
        _debug_input(openai_kwargs)

        stream = await async_client.chat.completions.create(**openai_kwargs)

        # Shared mutable state: tool-call accumulator + stop reason
        _tool_call_map: dict[int, dict] = {}  # index → {id, name, arguments}
        _stop_reason: list[str] = ["end_turn"]

        async def _async_generator():
            accumulated_text: list[str] = []
            async for chunk in stream:
                choices = chunk.choices
                if not choices:
                    continue
                delta = choices[0].delta
                finish = choices[0].finish_reason

                # Accumulate tool call deltas
                if delta and delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in _tool_call_map:
                            _tool_call_map[idx] = {"id": "", "name": "", "arguments": ""}
                        entry = _tool_call_map[idx]
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                entry["name"] += tc.function.name
                            if tc.function.arguments:
                                entry["arguments"] += tc.function.arguments

                # Yield text chunks for real-time frontend display
                if delta and delta.content:
                    accumulated_text.append(delta.content)
                    yield delta.content

                # Capture finish reason (typically on final chunk)
                if finish:
                    if finish == "tool_calls":
                        _stop_reason[0] = "tool_use"
                    elif finish == "length":
                        _stop_reason[0] = "max_tokens"
                    else:
                        _stop_reason[0] = "end_turn"

            # ── DEBUG: model output (after stream exhausted) ─────────────
            _debug_output(accumulated_text, _tool_call_map, _stop_reason[0])

        agen = _async_generator()
        return StreamResult(agen, _tool_call_map, _stop_reason)

    # ------------------------------------------------------------------
    def report_error(self, provider: str) -> None:
        """Mark an error for the given provider."""
        if provider == "cloud":
            self.stats.cloud_errors += 1
        else:
            self.stats.local_errors += 1

    # ------------------------------------------------------------------
    def _judge_with_local(self, message: str, available_tools: set) -> RouteDecision:
        """Ask the local model to judge which provider to use"""
        if not self.local_client:
            raise RuntimeError("No local client available for routing judgment")

        # 优化 Prompt，加入明确的 Few-shot 示例
        user_prompt = f"""Message: {message}

Examples:
- "帮我总结一下这篇论文" -> {{"model": "local", "tools_needed": true, "selected_tool": "read_file", "confidence": 0.9, "reason": "simple read task"}}
- "对比这两篇论文的创新点" -> {{"model": "cloud", "tools_needed": true, "selected_tool": "search_papers", "confidence": 0.9, "reason": "complex reasoning"}}
Now, reason about which model should handle this message and output your decision as JSON like above, with keys: model (local/cloud), confidence (0.0-1.0), reason (short text)."""

        try:
            resp = self.local_client.chat.completions.create(
                model=self.local_model,
                messages=[
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=1.0,
                top_p=0.95,
                top_k=64,
                response_format={"type": "json_object"},  # 确保本地模型支持此参数
            )
            raw = resp.choices[0].message.content or "{}"
            print(f"{_BOLD}[Router Judge] Raw local model response: {repr(raw)}")

            # 核心修复：使用正则提取 JSON，防止小模型输出多余字符导致解析崩溃
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in local model response")

        except Exception as e:
            # 核心修复：如果本地路由判断失败，默认走 LOCAL 尝试，而不是直接浪费 Cloud 额度
            # 除非你的 local 模型连基本对话都做不到，那可以改回 cloud
            print(f"[Router Warning] Local judge failed: {e}. Falling back to local by default.")
            return RouteDecision(provider="local", model=self.local_model, tools_needed=False, confidence=0.3, reason="local judge error, trying local as fallback")

        provider = data.get("model", "local")  # 默认改为 local
        if provider == "local" and len(message) > 2000:
            provider = "cloud"

        return RouteDecision(
            provider=provider if provider in ("local", "cloud") else "local",
            model=self.local_model if provider == "local" else CLOUD_MODEL,
            tools_needed=data.get("tools_needed", True),
            selected_tool=data.get("selected_tool", ""),
            confidence=data.get("confidence", 0.5),
            reason=data.get("reason", "local judge"),
        )
