"""
Error Recovery — retry logic, rate-limit handling, and prompt-too-long recovery.

Handles three classes of API errors transparently:
  1. 429 Rate Limit  → exponential backoff + jitter
  2. 529 Overloaded  → automatic fallback model switch
  3. prompt-too-long → reactive context compaction

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import random
import time

from tandem_scholar.config import (
    BASE_DELAY_MS,
    DEFAULT_MAX_TOKENS,
    ESCALATED_MAX_TOKENS,
    FALLBACK_MODEL,
    MAX_CONSECUTIVE_529,
    MAX_RECOVERY_RETRIES,
    MAX_RETRIES,
    PRIMARY_MODEL,
)

CONTINUATION_PROMPT = "Continue from the previous response. Do not repeat completed work."


class RecoveryState:
    """Mutable state tracking across error-recovery attempts."""

    def __init__(self) -> None:
        self.has_escalated: bool = False
        self.recovery_count: int = 0
        self.consecutive_529: int = 0
        self.has_attempted_reactive_compact: bool = False
        self.current_model: str = PRIMARY_MODEL


def retry_delay(attempt: int) -> float:
    """Exponential backoff (500ms base) with ±12.5% jitter."""
    base = min(BASE_DELAY_MS * (2**attempt), 32_000) / 1000
    return base + random.uniform(0, base * 0.25)


def is_prompt_too_long_error(exc: Exception) -> bool:
    """Detect context-window-exceeded errors from the API."""
    msg = str(exc).lower()
    return ("prompt" in msg and "long" in msg) or "context_length_exceeded" in msg or "max_context_window" in msg


def with_retry(fn, state: RecoveryState):
    """
    Call *fn* with automatic retry on 429/529 errors.

    Raises RuntimeError if all retries are exhausted.
    """
    for attempt in range(MAX_RETRIES):
        try:
            result = fn()
            state.consecutive_529 = 0
            return result
        except Exception as exc:
            name = type(exc).__name__.lower()
            msg = str(exc).lower()

            # -- 429: rate limit --
            if "ratelimit" in name or "429" in msg:
                delay = retry_delay(attempt)
                print(f"  \033[33m[429] retry {attempt + 1}/{MAX_RETRIES} " f"after {delay:.1f}s\033[0m")
                time.sleep(delay)
                continue

            # -- 529: overloaded → fallback model --
            if "overloaded" in name or "529" in msg or "overloaded" in msg:
                state.consecutive_529 += 1
                if state.consecutive_529 >= MAX_CONSECUTIVE_529 and FALLBACK_MODEL:
                    state.current_model = FALLBACK_MODEL
                    state.consecutive_529 = 0
                    print(f"  \033[31m[529] switching to {FALLBACK_MODEL}\033[0m")
                delay = retry_delay(attempt)
                print(f"  \033[33m[529] retry {attempt + 1}/{MAX_RETRIES} " f"after {delay:.1f}s\033[0m")
                time.sleep(delay)
                continue

            raise

    raise RuntimeError(f"Max retries ({MAX_RETRIES}) exceeded")


def handle_max_tokens(messages: list, response, state: RecoveryState) -> int:
    """
    Handle a max_tokens stop reason.

    Returns the (possibly escalated) max_tokens value for the next attempt,
    or injects a CONTINUATION_PROMPT.  Returns -1 if we should stop.
    """
    if not state.has_escalated:
        state.has_escalated = True
        print(f"  \033[33m[max_tokens] retry with {ESCALATED_MAX_TOKENS}\033[0m")
        return ESCALATED_MAX_TOKENS

    messages.append({"role": "assistant", "content": response.content})
    if state.recovery_count < MAX_RECOVERY_RETRIES:
        messages.append({"role": "user", "content": CONTINUATION_PROMPT})
        state.recovery_count += 1
        return DEFAULT_MAX_TOKENS

    return -1
