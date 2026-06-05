"""
Subagent — fresh-context child agents for isolated research & writing.

Spawns a child agent with messages=[] (fresh context), shares the
filesystem, and returns only a summary.  This prevents noisy subtask
details from polluting the parent's conversation.

    Parent agent                     Subagent
    +------------------+             +------------------+
    | messages=[...]   |             | messages=[]      |  <-- fresh
    |                  |  dispatch   |                  |
    | tool: task       | ----------> | while tool_use: |
    |   prompt="..."   |             |   call tools     |
    |                  |  summary    |                  |
    |   result = "..." | <---------- | return last text |
    +------------------+             +------------------+

Derived from: s04_subagent.py (learn-claude-code)
"""

from __future__ import annotations

from tandem_scholar.core.agent_loop import run_agent_loop
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.core.hooks import on_subagent_start, on_subagent_done

SUBAGENT_SYSTEM = "You are a subagent for Tandem Scholar. " "Complete the given task thoroughly, then summarise your findings " "concisely for the parent agent."

# Subagents get read-only + search tools by default.
# The caller can pass additional tool registries for write access.
SUBAGENT_BASE_TOOLS = ToolRegistry()


def run_subagent(
    prompt: str,
    *,
    tool_registry: ToolRegistry | None = None,
    system_prompt: str | None = None,
    max_tokens: int = 8000,
    max_iterations: int = 30,
    description: str = "subtask",
) -> str:
    """
    Spawn a subagent with fresh context and filtered tools.

    Parameters
    ----------
    prompt : str
        The task description for the subagent.
    tool_registry : ToolRegistry, optional
        Tools available to the subagent.  Defaults to SUBAGENT_BASE_TOOLS.
    system_prompt : str, optional
        Override the default subagent system prompt.
    max_tokens : int
        Max tokens per LLM response.
    max_iterations : int
        Safety limit on tool-call rounds.
    description : str
        Short label for logging/hooks.

    Returns
    -------
    str
        The subagent's final text summary (tool internals are discarded).
    """
    on_subagent_start(prompt, description)

    tools = tool_registry or SUBAGENT_BASE_TOOLS
    sys_prompt = system_prompt or SUBAGENT_SYSTEM

    messages = [{"role": "user", "content": prompt}]

    # Build a dispatch-only handler map from the registry
    handlers = {name: (lambda n: lambda **kw: tools.dispatch(n, **kw))(name) for name in tools.tool_names}

    run_agent_loop(
        messages=messages,
        system_prompt=sys_prompt,
        tools=tools.definitions,
        tool_handlers=handlers,
        max_tokens=max_tokens,
        max_iterations=max_iterations,
    )

    # Extract the final text blocks (discard tool_use internals)
    final_parts: list[str] = []
    for msg in reversed(messages):
        if msg["role"] == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if hasattr(block, "text"):
                        final_parts.append(block.text)
            break

    result = "".join(final_parts) or "(subagent produced no summary)"
    on_subagent_done(description, result)
    return result
