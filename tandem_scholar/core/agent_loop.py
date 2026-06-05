"""
Agent Loop — the heartbeat of the harness.

This is the universal pattern: feed tool results back to the model
until the model decides to stop.  The loop itself never changes;
only the tools, system prompt, and knowledge differ across domains.

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> |  Tool   |
    |  prompt  |      |       |      | execute |
    +----------+      +---+---+      +----+----+
                          ^               |
                          |   tool_result |
                          +---------------+
                          (loop continues)

Derived from: s01_agent_loop.py (learn-claude-code)
"""

from anthropic import Anthropic

from tandem_scholar.config import ANTHROPIC_BASE_URL, MODEL

client = Anthropic(base_url=ANTHROPIC_BASE_URL)


def run_agent_loop(
    messages: list,
    system_prompt: str,
    tools: list,
    tool_handlers: dict,
    *,
    max_tokens: int = 8000,
    max_iterations: int = 50,
    on_before_llm: callable = None,
    on_tool_exec: callable = None,
) -> list:
    """
    Core agent loop — the engine shared by lead agent, subagents,
    and teammates alike.

    Parameters
    ----------
    messages : list
        Conversation history (user/assistant messages).
    system_prompt : str
        System prompt injected into every LLM call.
    tools : list
        Anthropic-compatible tool definitions.
    tool_handlers : dict
        Mapping of tool_name -> callable(**inputs) -> str.
    max_tokens : int
        Max tokens per LLM response.
    max_iterations : int
        Safety limit on tool-call rounds.
    on_before_llm : callable, optional
        Hook invoked before each LLM call.  Receives (messages).
        Used by context compaction and background-notification drain.
    on_tool_exec : callable, optional
        Hook invoked before each tool execution.  Receives (tool_name, inputs).

    Returns
    -------
    list
        Updated messages list (mutated in-place as well).
    """
    for _ in range(max_iterations):
        # -- Pre-LLM hook: compact context, drain bg notifications, etc. --
        if on_before_llm:
            on_before_llm(messages)

        response = client.messages.create(
            model=MODEL,
            system=system_prompt,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )

        # Append assistant turn (may contain text + tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        # Done — model responded with text only
        if response.stop_reason != "tool_use":
            return messages

        # Execute each tool call and collect results
        results = []
        for block in response.content:
            if block.type == "tool_use":
                if on_tool_exec:
                    on_tool_exec(block.name, dict(block.input))
                handler = tool_handlers.get(block.name)
                if handler is None:
                    output = f"Unknown tool: {block.name}"
                else:
                    try:
                        output = str(handler(**block.input))
                    except Exception as exc:
                        output = f"Tool error ({block.name}): {exc}"
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": output,
                    }
                )

        messages.append({"role": "user", "content": results})

    return messages
