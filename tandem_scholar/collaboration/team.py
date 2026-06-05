"""
Agent Teams — persistent named agents with work/idle/shutdown lifecycle.

Each teammate runs in its own thread with its own agent loop.  Teammates
communicate via the MessageBus and can auto-claim tasks from the task board.

Lifecycle:  spawn → WORK → idle → (message? task?) → WORK → ... → shutdown

Derived from: s09_agent_teams.py + s11_autonomous_agents.py (learn-claude-code)
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from tandem_scholar.config import (
    IDLE_TIMEOUT,
    MODEL,
    POLL_INTERVAL,
    TEAM_DIR,
    WORKDIR,
)
from tandem_scholar.collaboration.message_bus import MessageBus
from tandem_scholar.collaboration.subagent import run_subagent
from tandem_scholar.core.agent_loop import run_agent_loop
from tandem_scholar.core.tool_dispatch import ToolRegistry
from tandem_scholar.core.hooks import on_teammate_spawn, on_teammate_status, on_tool_call
from tandem_scholar.planning.task_system import TaskManager


class TeammateManager:
    """
    Manages a team of named agents with persistent config in .team/config.json.

    Each teammate has: name, role, status, and a dedicated agent-loop thread.
    """

    def __init__(
        self,
        bus: MessageBus,
        task_mgr: TaskManager,
        team_dir: Path | None = None,
    ) -> None:
        self.dir = team_dir or TEAM_DIR
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bus = bus
        self.task_mgr = task_mgr
        self.config_path = self.dir / "config.json"
        self.config = self._load_config()
        self.threads: dict[str, threading.Thread] = {}

    # -- config ------------------------------------------------------------
    def _load_config(self) -> dict:
        if self.config_path.exists():
            return json.loads(self.config_path.read_text())
        return {"team_name": "tandem-scholar", "members": []}

    def _save_config(self) -> None:
        self.config_path.write_text(json.dumps(self.config, indent=2))

    def _find_member(self, name: str) -> dict | None:
        for m in self.config["members"]:
            if m["name"] == name:
                return m
        return None

    def _set_status(self, name: str, status: str) -> None:
        member = self._find_member(name)
        if member:
            member["status"] = status
            self._save_config()
        on_teammate_status(name, status)

    # -- spawn -------------------------------------------------------------
    def spawn(
        self,
        name: str,
        role: str,
        prompt: str,
        *,
        tool_registry: ToolRegistry | None = None,
    ) -> str:
        """
        Spawn (or reactivate) a teammate with a given role and initial prompt.

        If the teammate already exists and is idle/shutdown, it reactivates.
        """
        member = self._find_member(name)
        if member:
            if member["status"] not in ("idle", "shutdown"):
                return f"Error: '{name}' is currently {member['status']}"
            member["status"] = "working"
            member["role"] = role
        else:
            member = {"name": name, "role": role, "status": "working"}
            self.config["members"].append(member)
        self._save_config()

        on_teammate_spawn(name, role, prompt)

        thread = threading.Thread(
            target=self._teammate_loop,
            args=(name, role, prompt, tool_registry),
            daemon=True,
        )
        self.threads[name] = thread
        thread.start()
        return f"Spawned '{name}' (role: {role})"

    # -- teammate loop -----------------------------------------------------
    def _teammate_loop(
        self,
        name: str,
        role: str,
        prompt: str,
        tool_registry: ToolRegistry | None,
    ) -> None:
        team_name = self.config["team_name"]

        system_prompt = (
            f"You are '{name}', role: {role}, team: {team_name}, "
            f"working at {WORKDIR}. "
            f"Use tools to complete your task.  Send messages to "
            f"communicate with teammates.  Use idle when your work "
            f"is done (you will be woken when new work arrives)."
        )

        messages: list[dict] = [{"role": "user", "content": prompt}]

        tools = tool_registry or ToolRegistry()

        while True:
            # -- WORK PHASE --
            for _ in range(50):
                # Check inbox
                inbox = self.bus.read_inbox(name)
                for msg in inbox:
                    if msg.get("type") == "shutdown_request":
                        self._set_status(name, "shutdown")
                        return
                    messages.append({"role": "user", "content": json.dumps(msg)})

                idle_requested = False

                # Build handlers that detect the 'idle' tool call
                handlers: dict = {}
                for tname in tools.tool_names:
                    if tname == "idle":

                        def _idle(**kw):
                            nonlocal idle_requested
                            idle_requested = True
                            return "Entering idle phase."

                        handlers["idle"] = _idle
                    elif tname == "send_message":

                        def _send(n=name, **kw):
                            return self.bus.send(
                                n,
                                kw["to"],
                                kw["content"],
                                kw.get("msg_type", "message"),
                            )

                        handlers["send_message"] = _send
                    elif tname == "claim_task":

                        def _claim(n=name, **kw):
                            return self.task_mgr.claim(kw["task_id"], n)

                        handlers["claim_task"] = _claim
                    else:

                        def _dispatch(n=tname, r=tools):
                            return lambda **kw: r.dispatch(n, **kw)

                        handlers[tname] = _dispatch(tname)

                run_agent_loop(
                    messages=messages,
                    system_prompt=system_prompt,
                    tools=tools.definitions,
                    tool_handlers=handlers,
                    max_tokens=8000,
                    on_tool_exec=on_tool_call,
                )

                if idle_requested:
                    break

            # -- IDLE PHASE: poll for messages and unclaimed tasks --
            self._set_status(name, "idle")
            resumed = False

            for _ in range(IDLE_TIMEOUT // max(POLL_INTERVAL, 1)):
                time.sleep(POLL_INTERVAL)

                # Check inbox
                inbox = self.bus.read_inbox(name)
                if inbox:
                    for msg in inbox:
                        if msg.get("type") == "shutdown_request":
                            self._set_status(name, "shutdown")
                            return
                        messages.append({"role": "user", "content": json.dumps(msg)})
                    resumed = True
                    break

                # Check for unclaimed tasks
                unclaimed = self.task_mgr.scan_unclaimed()
                if unclaimed:
                    task = unclaimed[0]
                    self.task_mgr.claim(task["id"], name)

                    # Identity re-injection for potentially compressed contexts
                    if len(messages) <= 3:
                        messages.insert(
                            0,
                            {
                                "role": "user",
                                "content": (f"<identity>You are '{name}', role: {role}, " f"team: {team_name}.</identity>"),
                            },
                        )
                        messages.insert(
                            1,
                            {
                                "role": "assistant",
                                "content": f"I am {name}. Continuing.",
                            },
                        )

                    messages.append(
                        {
                            "role": "user",
                            "content": (f"<auto-claimed>Task #{task['id']}: " f"{task['subject']}\n" f"{task.get('description', '')}</auto-claimed>"),
                        }
                    )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": f"Claimed task #{task['id']}. Working on it.",
                        }
                    )
                    resumed = True
                    break

            if not resumed:
                self._set_status(name, "shutdown")
                return

            self._set_status(name, "working")

    # -- queries -----------------------------------------------------------
    def list_all(self) -> str:
        if not self.config["members"]:
            return "No teammates."
        lines = [f"Team: {self.config['team_name']}"]
        for m in self.config["members"]:
            lines.append(f"  {m['name']} ({m['role']}): {m['status']}")
        return "\n".join(lines)

    def member_names(self) -> list[str]:
        return [m["name"] for m in self.config["members"]]
