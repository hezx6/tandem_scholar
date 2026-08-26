"""
Streaming latency metrics for LLM calls.

Measures TTFT / TPOT / throughput per streamed model call, aggregates them
across a conversation, and persists a JSONL history to ``logs/metrics.jsonl``.

Definitions
-----------
TTFT   — Time To First Token:  request sent → first output token arrives.
TPOT   — Time Per Output Token: decode phase duration ÷ output tokens.
Throughput — output tokens generated per second (decode phase).
           (TPOT and throughput are exact reciprocals of each other.)

Token counting
--------------
We ask the server for exact usage via ``stream_options={"include_usage": True}``.
Servers that reject that option (many local OpenAI-compatible backends) fall
back to estimating tokens from output characters (chars / 4), flagged via
``completion_estimated``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from tandem_scholar.config import LOGS_DIR

# Rough chars-per-token heuristic for servers that don't report usage.
_CHARS_PER_TOKEN = 4.0

_METRICS_LOG = LOGS_DIR / "metrics.jsonl"


@dataclass
class StreamMetrics:
    """Per-call streaming metrics for a single LLM response."""

    model: str = ""
    provider: str = ""  # "cloud" | "local"
    round_num: int = 0

    # perf_counter() timestamps (monotonic, unaffected by wall-clock jumps)
    request_sent_at: float = 0.0
    first_token_at: float | None = None
    last_token_at: float | None = None

    # token counts (exact when server usage available, else estimated)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_estimated: bool = False
    completion_estimated: bool = False

    # ------------------------------------------------------------------
    @property
    def ttft(self) -> float | None:
        """Seconds until the first output token (None if no output)."""
        if self.first_token_at is None or self.request_sent_at <= 0:
            return None
        return self.first_token_at - self.request_sent_at

    @property
    def generation_time(self) -> float | None:
        """Seconds between first and last token (decode phase only)."""
        if self.first_token_at is None or self.last_token_at is None:
            return None
        return max(0.0, self.last_token_at - self.first_token_at)

    @property
    def wall_time(self) -> float | None:
        """Total seconds from request sent to stream end."""
        if self.last_token_at is None or self.request_sent_at <= 0:
            return None
        return max(0.0, self.last_token_at - self.request_sent_at)

    @property
    def tpot(self) -> float | None:
        """Seconds per output token (decode phase). None if no output."""
        gen = self.generation_time
        if gen is None or gen <= 0 or self.completion_tokens <= 0:
            return None
        return gen / self.completion_tokens

    @property
    def tpot_ms(self) -> float | None:
        t = self.tpot
        return None if t is None else t * 1000.0

    @property
    def tokens_per_sec(self) -> float | None:
        """Output tokens generated per second (decode phase)."""
        gen = self.generation_time
        if gen is None or gen <= 0 or self.completion_tokens <= 0:
            return None
        return self.completion_tokens / gen

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["ttft"] = self.ttft
        d["tpot"] = self.tpot
        d["tpot_ms"] = self.tpot_ms
        d["tokens_per_sec"] = self.tokens_per_sec
        d["generation_time"] = self.generation_time
        d["wall_time"] = self.wall_time
        return d

    def fmt(self) -> str:
        """One-line human-readable summary (empty string if nothing measured)."""
        parts = []
        if self.ttft is not None:
            parts.append(f"TTFT {self.ttft * 1000:.0f}ms")
        if self.tpot_ms is not None:
            parts.append(f"TPOT {self.tpot_ms:.0f}ms/tok")
        if self.tokens_per_sec is not None:
            parts.append(f"{self.tokens_per_sec:.1f} tok/s")
        if self.completion_tokens:
            tag = "~" if self.completion_estimated else ""
            parts.append(f"{tag}{self.completion_tokens} out")
        return " · ".join(parts)

    @staticmethod
    def _fmt_seconds(secs: float | None) -> str:
        if secs is None:
            return "—"
        return f"{secs * 1000:.0f}ms" if secs < 1.0 else f"{secs:.2f}s"


@dataclass
class SessionStats:
    """Aggregated streaming stats across a conversation."""

    calls: list[dict] = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        return len(self.calls)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(c.get("prompt_tokens", 0) for c in self.calls)

    @property
    def total_completion_tokens(self) -> int:
        return sum(c.get("completion_tokens", 0) for c in self.calls)

    @property
    def total_wall_time(self) -> float:
        return sum(c.get("wall_time") or 0.0 for c in self.calls)

    @property
    def avg_ttft(self) -> float | None:
        vals = [c["ttft"] for c in self.calls if c.get("ttft") is not None]
        return sum(vals) / len(vals) if vals else None

    @property
    def avg_tpot(self) -> float | None:
        vals = [c["tpot"] for c in self.calls if c.get("tpot") is not None]
        return sum(vals) / len(vals) if vals else None

    @property
    def avg_tokens_per_sec(self) -> float | None:
        vals = [c["tokens_per_sec"] for c in self.calls if c.get("tokens_per_sec") is not None]
        return sum(vals) / len(vals) if vals else None

    # ------------------------------------------------------------------
    def add(self, m: StreamMetrics) -> None:
        self.calls.append(m.to_dict())

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "avg_ttft": self.avg_ttft,
            "avg_tpot": self.avg_tpot,
            "avg_tokens_per_sec": self.avg_tokens_per_sec,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_wall_time": self.total_wall_time,
            "calls": self.calls,
        }


def estimate_tokens_from_chars(chars: int) -> int:
    """Rough token estimate from character count."""
    return max(1, round(chars / _CHARS_PER_TOKEN))


def estimate_prompt_tokens(messages: list) -> int:
    """Rough prompt-token estimate from message contents."""
    total_chars = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            total_chars += len(c)
        elif isinstance(c, list):
            for b in c:
                if isinstance(b, dict):
                    total_chars += len(str(b.get("text", b.get("content", ""))))
        else:
            total_chars += len(str(c))
    return estimate_tokens_from_chars(total_chars)


def log_metrics_entry(entry: dict) -> None:
    """Append one metrics record to ``logs/metrics.jsonl`` (thread-safe-ish)."""
    try:
        _METRICS_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            **entry,
        }
        with open(_METRICS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:  # logging must never break the UI
        print(f"[metrics] failed to log entry: {exc}")


def mark_timestamp() -> float:
    """Monotonic timestamp (thin wrapper to keep the API obvious)."""
    return time.perf_counter()
