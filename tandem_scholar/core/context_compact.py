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

import asyncio
import json
import time
from pathlib import Path

from openai import OpenAI

from tandem_scholar.config import (
    CLOUD_BASE_URL,
    CLOUD_API_KEY,
    CLOUD_MODEL,
    CONTEXT_LIMIT,
    KEEP_RECENT_TOOL_RESULTS,
    PERSIST_THRESHOLD,
    TOKEN_THRESHOLD,
    TOOL_RESULTS_DIR,
    TRANSCRIPT_DIR,
)

client = OpenAI(base_url=CLOUD_BASE_URL, api_key=CLOUD_API_KEY) if CLOUD_API_KEY else None
DEFAULT_MODEL = CLOUD_MODEL

# Tier 1: 始终保留完整结果（短结果或极高价值）
# 这些工具的结果通常较短，或对后续步骤绝对关键
FULL_PRESERVE_TOOLS = {
    "get_paper",  # BibTeX / metadata / abstract，短且后续必须引用
    "search_entity",  # 实体定义 + paper_ids，后续链式调用入口
    "get_paper_subgraph",  # 论文图谱结构，包含 paper_ids
    "explore_relation",  # 关系路径，包含 paper_ids
    "manage_bibliography",  # 操作结果确认
}

# Tier 2: 摘要级保留（结果很长，但包含关键结构化信息）
# 压缩时提取关键元数据，丢弃冗余描述
SUMMARIZE_TOOLS = {
    "get_paper",  # 保留 标题+作者+paper_id+摘要前两句（metadata 格式时）
    "read_file",  # 保留 路径+行范围+内容摘要
    "retrieve_chunks",  # 保留 paper_ids+查询+关键发现
    "search_papers",  # 保留 搜索词+命中数量+top3论文ID
}

# Tier 3: 可安全压缩（一次性使用，无后续依赖）
COMPRESS_TOOLS = {
    "check_grammar",
    "compile_latex",
    "bash",
    "glob",
    "write_file",
    "edit_file",
    # compile_latex 移到 Tier 3：编译结果只需看一次
}

# 保留最近的 N 个 tool results 不压缩（给 Agent 工作记忆窗口）
KEEP_RECENT = 15

# 熔断器：连续 auto-compact 次数上限，超过后停止自动压缩
MAX_AUTO_COMPACT = 3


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
def snip_compact(messages: list, max_messages: int = 30) -> list:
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
import re


def _summarize_tool_result(tool_name: str, content: str) -> str:
    """
    为 Tier 2 工具生成结构化摘要。
    保留关键元数据，丢弃冗余原文。
    """
    MAX_SUMMARY_LEN = 600

    if tool_name == "get_paper":
        # get_paper (metadata format) 结果通常以 "📄 Title..." 开头
        # 策略：保留元数据头部（标题、作者、ID、摘要前几句）
        lines = content.split("\n")
        summary_lines = []
        in_abstract = False
        abstract_lines = 0

        for line in lines:
            # 始终保留元数据行
            if any(line.strip().startswith(prefix) for prefix in ["📄", "arXiv ID:", "Published:", "Authors:", "URL:"]):
                summary_lines.append(line)
            # 摘要部分只保留前 3 句
            elif line.strip().startswith("--- Abstract ---"):
                summary_lines.append(line)
                in_abstract = True
            elif in_abstract:
                summary_lines.append(line)
                abstract_lines += 1
                # 摘要保留前 3 句或 300 字符
                if (line.strip().endswith(".") and abstract_lines >= 3) or sum(len(l) for l in summary_lines) > 400:
                    summary_lines.append("[...abstract truncated...]")
                    break
            else:
                # 跳过全文内容
                if line.strip().startswith("--- Full Text"):
                    summary_lines.append("[Full text omitted in compression]")
                    break

        result = "\n".join(summary_lines)
        return result[:MAX_SUMMARY_LEN] + "\n[/Cached get_paper]"

    elif tool_name == "search_entity":
        # search_entity 结果包含实体定义和 paper_ids
        # 策略：保留定义 + paper_ids 列表
        summary = f"[Cached search_entity]\n"
        # 尝试提取 paper_ids（通常格式如 "paper_ids": [...] 或 arXiv:XXXX）
        paper_ids = re.findall(r'arXiv:\d+\.\d+|paper_id["\s:=]+["\']?(\d+\.\d+)', content)
        if paper_ids:
            summary += f"Paper IDs: {', '.join(set(paper_ids))}\n"

        # 保留定义的前 200 字符
        def_match = re.search(r'(definition|summary|description)["\s:=]+["\']?(.{10,300})', content, re.IGNORECASE)
        if def_match:
            summary += f"Definition: {def_match.group(2)[:200]}\n"
        else:
            # 退路：保留前 300 字符
            summary += content[:300] + "\n"

        return summary[:MAX_SUMMARY_LEN] + "\n[/Cached]"

    elif tool_name == "read_file":
        # read_file 结果是文件内容
        # 策略：只保留"读了什么"的索引，丢弃原文
        # 注意：调用时我们无法直接获取行号参数，但可以保留首尾片段
        lines = content.split("\n")
        total_lines = len(lines)

        if total_lines <= 10:
            # 短文件全保留
            return content

        # 长文件：保留首 3 行 + 尾 2 行 + 行数统计
        head = "\n".join(lines[:3])
        tail = "\n".join(lines[-2:])
        summary = f"[Cached read_file ({total_lines} lines)]\n" f"--- HEAD ---\n{head}\n" f"--- ... {total_lines - 5} lines omitted ... ---\n" f"--- TAIL ---\n{tail}\n" f"[/Cached]"
        return summary[:MAX_SUMMARY_LEN]

    elif tool_name == "retrieve_chunks":
        # retrieve_chunks 包含原文片段
        # 策略：保留每个 chunk 的第一句
        chunks = content.split("\n\n")
        summary = "[Cached retrieve_chunks]\n"
        for i, chunk in enumerate(chunks[:5]):  # 最多 5 个 chunk
            first_sentence = chunk.split(".")[0] + "."
            summary += f"Chunk {i+1}: {first_sentence[:150]}\n"
        if len(chunks) > 5:
            summary += f"... and {len(chunks)-5} more chunks\n"
        return summary[:MAX_SUMMARY_LEN] + "[/Cached]"

    elif tool_name == "search_papers":
        # search_papers 返回论文列表
        # 策略：保留查询词 + 命中数 + 前 3 篇的 ID
        summary = "[Cached search_papers]\n"
        # 提取 arXiv ID
        ids = re.findall(r"arxiv:(\d+\.\d+)", content, re.IGNORECASE)
        if ids:
            summary += f"Top results: arXiv:{', arXiv:'.join(ids[:3])}\n"
        summary += f"[...{len(content)} chars total]\n"
        return summary[:MAX_SUMMARY_LEN] + "[/Cached]"

    else:
        # 未知 Tier 2 工具，保留前 300 字符
        return f"[Previous: used {tool_name}]\n{content[:300]}..."


# For tool result compaction
def micro_compact(messages: list) -> list:
    """
    三级压缩：完整保留 → 摘要保留 → 占位符清除。

    替换规则：
    - 最近 KEEP_RECENT 个结果：完整保留
    - FULL_PRESERVE_TOOLS：完整保留
    - SUMMARIZE_TOOLS：摘要保留（关键元数据 + 截断原文）
    - 其他：[Previous: used {tool_name}]
    """
    tool_results: list[tuple[int, int, dict]] = []
    for msg_idx, msg in enumerate(messages):
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for part_idx, part in enumerate(msg["content"]):
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    tool_results.append((msg_idx, part_idx, part))

    if len(tool_results) <= KEEP_RECENT:
        return messages

    # 构建 tool_use_id → tool_name 映射
    tool_name_map: dict[str, str] = {}
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if hasattr(block, "type") and block.type == "tool_use":
                        tool_name_map[block.id] = block.name

    # 划分：最近 N 个保留，其余待处理
    to_process = tool_results[:-KEEP_RECENT]

    for _, _, result in to_process:
        content = result.get("content", "")
        if not isinstance(content, str) or len(content) <= 100:
            continue  # 短结果不压缩

        tool_id = result.get("tool_use_id", "")
        tool_name = tool_name_map.get(tool_id, "unknown")

        # Tier 1: 完整保留
        if tool_name in FULL_PRESERVE_TOOLS:
            continue

        # Tier 2: 摘要保留
        if tool_name in SUMMARIZE_TOOLS:
            result["content"] = _summarize_tool_result(tool_name, content)
            continue

        # Tier 3: 占位符清除
        # 检查是否在明确可压缩列表，或未知工具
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

    # Feed last ~32k chars to the model for summarisation
    conversation_text = json.dumps(messages, default=str)[-32_000:]

    focus_instruction = ""
    if focus:
        focus_instruction = f" Pay special attention to preserving details about: {focus}."

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Summarise this conversation for continuity. Include:\n"
                    "1) What was accomplished\n"
                    "2) Current state of the task\n"
                    "3) Key decisions made\n"
                    "4) Open questions\n\n"
                    "CRITICAL RULES:\n"
                    "- Preserve ALL arXiv IDs, DOIs, and citation keys mentioned "
                    "(e.g., arXiv:2505.11916, @Arrow).\n"
                    "- Preserve ALL paper_ids and entity names that were retrieved from Knowledge Graph or search.\n"
                    "- Preserve the file paths and line ranges that were read.\n"
                    "- If a tool call failed, mention WHAT failed (e.g., 'search_entity failed due to chromadb error').\n"
                    "- Do NOT fabricate information not present in the conversation.\n"
                    f"{focus_instruction}\n\n{conversation_text}"
                ),
            }
        ],
        max_tokens=2000,
    )

    summary = response.choices[0].message.content or "No summary generated."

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
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
    )
    return response.choices[0].message.content or "(empty summary)"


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
def prepare_context(messages: list, focus: str = "") -> list:
    """
    Run the full compaction pipeline before each LLM call:
      budget → snip → micro → (auto if needed)
    """
    tool_result_budget(messages)
    messages[:] = snip_compact(messages)
    micro_compact(messages)
    if estimate_size(messages) > CONTEXT_LIMIT:
        messages[:] = auto_compact(messages, focus=focus)
    return messages


# ---------------------------------------------------------------------------
# Pre-LLM hook (combines all layers)
# ---------------------------------------------------------------------------
class CompactionManager:
    """
    Manages the full compaction lifecycle.

    Call ``.before_llm(messages)`` before every LLM call — it runs
    the full pipeline (budget → snip → micro → auto).

    Circuit breaker: if auto-compact fires more than MAX_AUTO_COMPACT
    consecutive times, the circuit opens and auto-compact is skipped.
    The circuit resets when context drops back below the limit.
    """

    def __init__(self, focus: str = "") -> None:
        self.focus = focus
        self._auto_compact_count = 0
        self._circuit_open = False

    async def before_llm(self, messages: list) -> None:
        """Run full compaction pipeline with circuit breaker (async-safe)."""
        # Run budget → snip → micro first (always safe, non-blocking)
        tool_result_budget(messages)
        messages[:] = snip_compact(messages)
        micro_compact(messages)

        if estimate_size(messages) > CONTEXT_LIMIT:
            if self._circuit_open:
                print(f"  \033[33m[circuit breaker] auto-compact blocked " f"({self._auto_compact_count} consecutive, circuit OPEN)\033[0m")
                return

            self._auto_compact_count += 1
            print(f"  \033[33m[auto-compact] #{self._auto_compact_count} " f"(limit: {MAX_AUTO_COMPACT})…\033[0m")

            if self._auto_compact_count >= MAX_AUTO_COMPACT:
                self._circuit_open = True
                print(f"  \033[31m[circuit breaker] TRIPPED after " f"{self._auto_compact_count} consecutive auto-compacts. " f"Auto-compact disabled for remainder of session.\033[0m")

            # Offload the blocking OpenAI call to a thread to avoid blocking the event loop
            messages[:] = await asyncio.to_thread(auto_compact, messages, focus=self.focus)
        else:
            # Context is healthy — reset circuit
            if self._auto_compact_count > 0:
                print(f"  \033[32m[circuit breaker] RESET " f"(was {self._auto_compact_count} consecutive, now healthy)\033[0m")
            self._auto_compact_count = 0
            self._circuit_open = False
