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

import json

from openai import OpenAI

from tandem_scholar.config import CLOUD_BASE_URL, CLOUD_API_KEY, CLOUD_MODEL

client = OpenAI(base_url=CLOUD_BASE_URL, api_key=CLOUD_API_KEY) if CLOUD_API_KEY else None
DEFAULT_MODEL = CLOUD_MODEL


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

        # Build OpenAI-compatible request
        openai_kwargs = {
            "model": DEFAULT_MODEL,
            "messages": [{"role": "system", "content": system_prompt}] + messages if system_prompt else messages,
            "max_tokens": max_tokens,
        }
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

        response = client.chat.completions.create(**openai_kwargs)
        choice = response.choices[0]

        # Convert OpenAI response to internal content blocks
        content = []
        if choice.message.content:
            content.append({"type": "text", "text": choice.message.content})
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                content.append({"type": "tool_use", "id": tc.id, "name": tc.function.name, "input": args})

        finish_reason = choice.finish_reason
        stop_reason = "tool_use" if finish_reason == "tool_calls" else ("end_turn" if finish_reason == "stop" else "max_tokens")

        messages.append({"role": "assistant", "content": content})

        if stop_reason != "tool_use":
            return messages

        # Execute each tool call and collect results
        results = []
        for block in content:
            if block["type"] == "tool_use":
                if on_tool_exec:
                    on_tool_exec(block["name"], block["input"])
                handler = tool_handlers.get(block["name"])
                if handler is None:
                    output = f"Unknown tool: {block['name']}"
                else:
                    try:
                        output = str(handler(**block["input"]))
                    except Exception as exc:
                        output = f"Tool error ({block['name']}): {exc}"
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block["id"],
                        "content": output,
                    }
                )

        messages.append({"role": "user", "content": results})

    return messages
