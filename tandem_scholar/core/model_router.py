"""
Model Router — adaptive local/cloud model selection with smart routing.

Architecture (powered by tandem_scholar.routing — adapted from RouteLLM)::

                    User Input
                        │
                        ▼
               ┌─────────────────┐
               │   ModelRouter    │  ← wraps routing.Controller
               │   .route()       │     with CascadeRouter
               └────────┬────────┘     (keyword + LLM judge)
                        │
             ┌──────────┴──────────┐
             ▼                     ▼
     ┌──────────────┐    ┌──────────────────┐
     │ Local Model   │    │  Cloud API        │
     │ (OpenAI SDK)  │    │  (OpenAI SDK)     │
     └──────────────┘    └──────────────────┘
             │                     │
             └──────────┬──────────┘
                        ▼
                 Agent Loop
"""

from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI, AsyncOpenAI

from tandem_scholar.config import (
    CLOUD_MODEL,
    LOCAL_MODEL,
    LOCAL_TEMPERATURE,
    LOCAL_TOP_P,
    LOCAL_TOP_K,
    LOGS_DIR,
)
from tandem_scholar.core.stream_metrics import (
    StreamMetrics,
    estimate_prompt_tokens,
    estimate_tokens_from_chars,
)
from tandem_scholar.routing import (
    Controller as RoutingController,
    RouteDecision,
    RouterStats,
    PreferenceStore,
)

# Re-export for backward compatibility
__all__ = ["ModelRouter", "RouteDecision", "RouterStats", "StreamResult"]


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

    lines = []
    lines.append(f"{_GREEN}{_BOLD} =========== LLM  INPUT ========= {_RESET}")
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

    # tool_names = ", ".join(t["function"]["name"] for t in tools) if tools else "(none)"
    # lines.append(f"  {_BOLD}tools:{_RESET}      {len(tools)} → {tool_names}")
    lines.append(f"{_GREEN}{_BOLD} ================================== {_RESET}")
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

    lines = []
    lines.append(f"{_YELLOW}{_BOLD} =========== LLM  OUTPUT ========= {_RESET}")
    lines.append(f"  {_BOLD}stop_reason:{_RESET} {reason_color}{stop_reason}{_RESET}")
    lines.append(f"  {_BOLD}text length:{_RESET} {len(full_text)} chars")
    lines.append(f"  {_BOLD}raw text:{_RESET}    {repr(full_text[:500])}{'...(truncated)' if len(full_text) > 500 else ''}")
    lines.append(f"  {_BOLD}tool_calls:{_RESET}  {len(tool_call_map)} call(s)")
    if tool_summary:
        lines.extend(tool_summary)
    else:
        lines.append(f"    {_DIM}(none){_RESET}")
    lines.append(f"{_YELLOW}{_BOLD}================================== {_RESET}")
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

    __slots__ = ("_agen", "_tool_call_map", "_stop_reason_holder", "_metrics")

    def __init__(self, agen, tool_call_map: dict, stop_reason_holder: list, metrics: StreamMetrics | None = None):
        self._agen = agen
        self._tool_call_map = tool_call_map
        self._stop_reason_holder = stop_reason_holder
        self._metrics = metrics or StreamMetrics()

    @property
    def metrics(self) -> StreamMetrics:
        """TTFT / TPOT / throughput for this call (populated after iteration)."""
        return self._metrics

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
    Routes between local (OpenAI-compatible) and cloud models.

    Backed by ``tandem_scholar.routing.Controller`` with a ``CascadeRouter``
    (keyword fast-path → LLM judge fallback).

    Usage::

        router = ModelRouter()
        decision = router.route("帮我写摘要")
        client, model = router.get_client(decision)
    """

    def __init__(self) -> None:
        # Routing controller (RouteLLM-adapted)
        self._controller = RoutingController(routers=["cascade"])

        # Expose raw clients for memory modules that need them directly
        self.cloud_client, _ = self._controller.get_client("cloud")
        self.async_cloud_client, _ = self._controller.get_async_client("cloud")
        self.local_client, self.local_model = self._controller.get_client("local")
        self.async_local_client, _ = self._controller.get_async_client("local")

        self.stats: RouterStats = self._controller.stats
        self._last_decision: RouteDecision | None = None

    # ------------------------------------------------------------------
    @property
    def available(self) -> dict:
        """Which providers are available."""
        return self._controller.available

    @property
    def last_decision(self) -> RouteDecision | None:
        return self._last_decision

    # ------------------------------------------------------------------
    # Phase 2: 偏好数据收集
    # ------------------------------------------------------------------
    def enable_preference_collection(self, store: PreferenceStore | None = None) -> None:
        """启用偏好数据收集（Phase 2 训练数据管线）。

        Args:
            store: 偏好存储器，为 None 则使用默认路径。
        """
        self._controller.enable_preference_collection(store)

    def record_outcome(
        self,
        prompt: str,
        was_accepted: bool = True,
        was_regenerated: bool = False,
        regenerated_provider: str = "",
    ) -> None:
        """记录路由结果（在用户交互完成后调用）。

        使用最后一次路由决策的 provider 信息。
        """
        dec = self._last_decision
        if dec is None:
            return
        self._controller.record_outcome(
            prompt=prompt,
            routed_provider=dec.provider,
            was_accepted=was_accepted,
            was_regenerated=was_regenerated,
            regenerated_provider=regenerated_provider,
        )

    # ------------------------------------------------------------------
    def route(
        self,
        message: str,
        tool_names: list[str] | None = None,
    ) -> RouteDecision:
        """
        Decide which model should handle this message.
        Delegates to ``routing.Controller.route_decision()``.
        """
        decision = self._controller.route_decision(
            message=message,
            tool_names=tool_names,
            router_name="cascade",
            threshold=0.5,
        )
        self._last_decision = decision
        return decision

    # ------------------------------------------------------------------
    def get_client(self, decision: RouteDecision | None = None):
        """
        Return the appropriate (client, model_name) tuple.

        For cloud → returns (cloud OpenAI client, cloud model id)
        For local → returns (local OpenAI client, local model id)
        """
        dec = decision or self._last_decision
        if dec is None:
            return self.cloud_client, CLOUD_MODEL
        client, model_name = self._controller.get_client(dec.provider)
        return client, dec.model or model_name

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

        # ── Streaming metrics: measure TTFT / TPOT / throughput ─────────
        metrics = StreamMetrics(model=model, provider=decision.provider)
        metrics.request_sent_at = time.perf_counter()

        # Ask for exact token usage. Some local OpenAI-compatible servers
        # reject `stream_options`; fall back to a plain call in that case.
        try:
            stream = await async_client.chat.completions.create(**openai_kwargs, stream_options={"include_usage": True})
        except openai.BadRequestError as exc:
            if "stream_options" in str(exc) or "include_usage" in str(exc):
                stream = await async_client.chat.completions.create(**openai_kwargs)
            else:
                raise

        # Shared mutable state: tool-call accumulator + stop reason
        _tool_call_map: dict[int, dict] = {}  # index → {id, name, arguments}
        _stop_reason: list[str] = ["end_turn"]
        _out_chars: list[int] = [0]  # chars of content + tool args (usage fallback)

        async def _async_generator():
            accumulated_text: list[str] = []
            try:
                async for chunk in stream:
                    # Capture exact usage (OpenAI sends a final chunk with
                    # empty choices + usage when include_usage is set).
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        metrics.prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                        metrics.completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                        metrics.total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
                        metrics.completion_estimated = False

                    choices = chunk.choices
                    if not choices:
                        continue
                    delta = choices[0].delta
                    finish = choices[0].finish_reason

                    # First output token (text or tool-call) → TTFT
                    if delta is not None and (delta.content or delta.tool_calls) and metrics.first_token_at is None:
                        metrics.first_token_at = time.perf_counter()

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
                                    _out_chars[0] += len(tc.function.name)
                                if tc.function.arguments:
                                    entry["arguments"] += tc.function.arguments
                                    _out_chars[0] += len(tc.function.arguments)

                    # Yield text chunks for real-time frontend display
                    if delta and delta.content:
                        accumulated_text.append(delta.content)
                        _out_chars[0] += len(delta.content)
                        yield delta.content

                    # Capture finish reason (typically on final chunk)
                    if finish:
                        if finish == "tool_calls":
                            _stop_reason[0] = "tool_use"
                        elif finish == "length":
                            _stop_reason[0] = "max_tokens"
                        else:
                            _stop_reason[0] = "end_turn"
            finally:
                metrics.last_token_at = time.perf_counter()
                # Fallback token estimates when the server sent no usage.
                if metrics.completion_tokens <= 0:
                    metrics.completion_tokens = estimate_tokens_from_chars(_out_chars[0])
                    metrics.completion_estimated = True
                if metrics.prompt_tokens <= 0:
                    metrics.prompt_tokens = estimate_prompt_tokens(openai_kwargs.get("messages", []))
                    metrics.prompt_estimated = True
                metrics.total_tokens = metrics.prompt_tokens + metrics.completion_tokens

            # ── DEBUG: model output (after stream exhausted) ─────────────
            _debug_output(accumulated_text, _tool_call_map, _stop_reason[0])

        agen = _async_generator()
        return StreamResult(agen, _tool_call_map, _stop_reason, metrics=metrics)

    # ------------------------------------------------------------------
    def report_error(self, provider: str) -> None:
        """Mark an error for the given provider."""
        self._controller.report_error(provider)
