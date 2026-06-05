"""
Context Compaction — three-layer compression for indefinite sessions.

Layer 1 (micro-compact):  Silently replace old tool_result content
                          with placeholders, preserving recent results
                          and reference-material tools.
Layer 2 (auto-compact):   When token count exceeds threshold, save
                          transcript to disk and ask the LLM to
                          summarise the conversation.
Layer 3 (manual compact): Model itself calls the 'compact' tool.

Derived from: s06_context_compact.py (learn-claude-code)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from anthropic import Anthropic

from tandem_scholar.config import (
    ANTHROPIC_BASE_URL,
    CONTEXT_LIMIT,
    KEEP_RECENT_TOOL_RESULTS,
    MODEL,
    PERSIST_THRESHOLD,
    TOKEN_THRESHOLD,
    TOOL_RESULTS_DIR,
    TRANSCRIPT_DIR,
)

client = Anthropic(base_url=ANTHROPIC_BASE_URL)

# Tools whose results should NEVER be cleared (reference material)
PRESERVE_RESULT_TOOLS = {"read_file", "fetch_paper", "compile_latex"}

# Number of most-recent tool results to keep intact
KEEP_RECENT = 3


# ---------------------------------------------------------------------------
# Token estimation (rough: ~4 chars per token)
# ---------------------------------------------------------------------------
def estimate_tokens(messages: list) -> int:
    return len(json.dumps(messages, default=str)) // 4


def estimate_size(messages: list) -> int:
    """Raw byte size of serialized messages."""
    return len(json.dumps(messages, default=str))


def collect_tool_results(messages: list) -> list[tuple[int, int, dict]]:
    """Return (msg_idx, part_idx, block) for every tool_result in messages."""
    found: list[tuple[int, int, dict]] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, list):
            continue
        for bi, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "tool_result":
                found.append((mi, bi, block))
    return found


# ---------------------------------------------------------------------------
# Large output persistence
# ---------------------------------------------------------------------------
def persist_large_output(tool_use_id: str, output: str) -> str:
    """Save oversized output to disk, return a reference + preview."""
    if len(output) <= PERSIST_THRESHOLD:
        return output
    TOOL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = TOOL_RESULTS_DIR / f"{tool_use_id}.txt"
    if not path.exists():
        path.write_text(output)
    return f"<persisted-output>\nFull output: {path}\n" f"Preview:\n{output[:2000]}\n</persisted-output>"


def tool_result_budget(messages: list, max_bytes: int = 200_000) -> list:
    """Shrink oversized tool_results in the most recent message."""
    if not messages:
        return messages
    last = messages[-1]
    content = last.get("content")
    if last.get("role") != "user" or not isinstance(content, list):
        return messages
    blocks = [(i, b) for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "tool_result"]
    total = sum(len(str(b.get("content", ""))) for _, b in blocks)
    if total <= max_bytes:
        return messages
    for _, block in sorted(
        blocks,
        key=lambda pair: len(str(pair[1].get("content", ""))),
        reverse=True,
    ):
        if total <= max_bytes:
            break
        text = str(block.get("content", ""))
        block["content"] = persist_large_output(block.get("tool_use_id", "unknown"), text)
        total = sum(len(str(b.get("content", ""))) for _, b in blocks)
    return messages


# ---------------------------------------------------------------------------
# Snip compact — aggressive message truncation
# ---------------------------------------------------------------------------
def snip_compact(messages: list, max_messages: int = 50) -> list:
    """Keep head + tail, replace middle with a placeholder."""
    if len(messages) <= max_messages:
        return messages
    keep_head, keep_tail = 3, max_messages - 3
    snipped = len(messages) - keep_head - keep_tail
    return messages[:keep_head] + [{"role": "user", "content": f"[snipped {snipped} messages]"}] + messages[-keep_tail:]


# ---------------------------------------------------------------------------
# Layer 0 — reactive compact (triggered by prompt-too-long errors)
# ---------------------------------------------------------------------------
def reactive_compact(messages: list) -> list:
    """Emergency compact: save transcript, summarise, keep last 5 messages."""
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with open(transcript_path, "w") as fh:
        for msg in messages:
            fh.write(json.dumps(msg, default=str) + "\n")
    print(f"  \033[31m[reactive compact] transcript saved: {transcript_path}\033[0m")
    try:
        summary = summarize_history(messages)
    except Exception:
        summary = "Earlier conversation was trimmed after a prompt-too-long error."
    return [
        {"role": "user", "content": f"[Reactive compact]\n\n{summary}"},
        *messages[-5:],
    ]


# ---------------------------------------------------------------------------
# Layer 1 — micro-compact
# ---------------------------------------------------------------------------
def micro_compact(messages: list) -> list:
    """
    Replace non-recent, non-preserved tool_result content with
    '[Previous: used {tool_name}]' placeholders.

    Mutates messages in-place.
    """
    # Collect every (msg_idx, part_idx, result_dict) for tool_result parts
    tool_results: list[tuple[int, int, dict]] = []
    for msg_idx, msg in enumerate(messages):
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for part_idx, part in enumerate(msg["content"]):
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    tool_results.append((msg_idx, part_idx, part))

    if len(tool_results) <= KEEP_RECENT:
        return messages

    # Map tool_use_id -> tool_name from preceding assistant messages
    tool_name_map: dict[str, str] = {}
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if hasattr(block, "type") and block.type == "tool_use":
                        tool_name_map[block.id] = block.name

    to_clear = tool_results[:-KEEP_RECENT]
    for _, _, result in to_clear:
        content = result.get("content", "")
        if not isinstance(content, str) or len(content) <= 100:
            continue
        tool_id = result.get("tool_use_id", "")
        tool_name = tool_name_map.get(tool_id, "unknown")
        if tool_name in PRESERVE_RESULT_TOOLS:
            continue
        result["content"] = f"[Previous: used {tool_name}]"

    return messages


# ---------------------------------------------------------------------------
# Layer 2 — auto-compact
# ---------------------------------------------------------------------------
def auto_compact(messages: list, focus: str = "") -> list:
    """
    Save full transcript to .transcripts/, ask the LLM to summarise,
    and replace *all* messages with the summary.

    Returns a fresh one-message list.
    """
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"

    with open(transcript_path, "w") as fh:
        for msg in messages:
            fh.write(json.dumps(msg, default=str) + "\n")

    # Feed last ~80k chars to the model for summarisation
    conversation_text = json.dumps(messages, default=str)[-80_000:]

    focus_instruction = ""
    if focus:
        focus_instruction = f" Pay special attention to preserving details about: {focus}."

    response = client.messages.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Summarise this conversation for continuity. Include: "
                    "1) What was accomplished, 2) Current state, "
                    "3) Key decisions made, 4) Open questions. "
                    "Be concise but preserve critical details."
                    f"{focus_instruction}\n\n{conversation_text}"
                ),
            }
        ],
        max_tokens=2000,
    )

    summary = next(
        (block.text for block in response.content if hasattr(block, "text")),
        "No summary generated.",
    )

    return [
        {
            "role": "user",
            "content": (f"[Conversation compressed. Transcript: {transcript_path}]\n\n{summary}"),
        }
    ]


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def summarize_history(messages: list) -> str:
    """Ask the LLM to summarise the conversation."""
    conversation = json.dumps(messages, default=str)[:80_000]
    prompt = "Summarise this conversation for continuity. Include: " "1) What was accomplished, 2) Current state, " "3) Key decisions made, 4) Open questions. " "Be concise but preserve critical details.\n\n" + conversation
    response = client.messages.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
    )
    return (
        next(
            (block.text for block in response.content if hasattr(block, "text")),
            "",
        )
        or "(empty summary)"
    )


def compact_history(messages: list) -> list:
    """Save transcript, return summary as a single-message list."""
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with open(transcript_path, "w") as fh:
        for msg in messages:
            fh.write(json.dumps(msg, default=str) + "\n")
    print(f"  \033[36m[compact] transcript saved: {transcript_path}\033[0m")
    summary = summarize_history(messages)
    return [
        {
            "role": "user",
            "content": f"[Compacted]\n\n{summary}",
        }
    ]


# ---------------------------------------------------------------------------
# Full context preparation pipeline
# ---------------------------------------------------------------------------
def prepare_context(messages: list) -> list:
    """
    Run the full compaction pipeline before each LLM call:
      budget → snip → micro → (auto if needed)
    """
    tool_result_budget(messages)
    messages[:] = snip_compact(messages)
    micro_compact(messages)
    if estimate_size(messages) > CONTEXT_LIMIT:
        messages[:] = compact_history(messages)
    return messages


# ---------------------------------------------------------------------------
# Pre-LLM hook (combines all layers)
# ---------------------------------------------------------------------------
class CompactionManager:
    """
    Manages the full compaction lifecycle.

    Call ``.before_llm(messages)`` before every LLM call — it runs
    the full pipeline (budget → snip → micro → auto).
    """

    def __init__(self, focus: str = "") -> None:
        self.focus = focus

    def before_llm(self, messages: list) -> None:
        """Run full compaction pipeline."""
        prepare_context(messages)
