"""
Message Bus — file-based JSONL inboxes for agent-to-agent communication.

Each teammate has a .team/inbox/{name}.jsonl file.  Messages are
appended by senders and drained (read-then-truncate) by receivers.

Message types:
    message               Normal text message
    broadcast             Sent to all teammates
    shutdown_request      Request graceful shutdown
    shutdown_response     Approve/reject shutdown
    plan_approval_response Approve/reject plan

Derived from: s09_agent_teams.py (learn-claude-code)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tandem_scholar.config import INBOX_DIR

VALID_MSG_TYPES = {
    "message",
    "broadcast",
    "shutdown_request",
    "shutdown_response",
    "plan_approval_response",
}


class MessageBus:
    """File-based messaging via JSONL inboxes."""

    def __init__(self, inbox_dir: Path | None = None) -> None:
        self.dir = inbox_dir or INBOX_DIR
        self.dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def send(
        self,
        sender: str,
        to: str,
        content: str,
        msg_type: str = "message",
        extra: dict | None = None,
    ) -> str:
        """Append a message to the recipient's inbox."""
        if msg_type not in VALID_MSG_TYPES:
            return f"Error: Invalid message type '{msg_type}'. " f"Valid: {sorted(VALID_MSG_TYPES)}"

        msg = {
            "type": msg_type,
            "from": sender,
            "content": content,
            "timestamp": time.time(),
        }
        if extra:
            msg.update(extra)

        inbox_path = self.dir / f"{to}.jsonl"
        with open(inbox_path, "a") as fh:
            fh.write(json.dumps(msg) + "\n")

        return f"Sent {msg_type} to {to}"

    # ------------------------------------------------------------------
    def read_inbox(self, name: str) -> list[dict]:
        """Read and drain all messages from a teammate's inbox."""
        inbox_path = self.dir / f"{name}.jsonl"
        if not inbox_path.exists():
            return []

        messages: list[dict] = []
        for line in inbox_path.read_text().strip().splitlines():
            if line:
                messages.append(json.loads(line))

        inbox_path.write_text("")  # drain
        return messages

    # ------------------------------------------------------------------
    def broadcast(self, sender: str, content: str, teammates: list[str]) -> str:
        """Send a broadcast message to all teammates except the sender."""
        count = 0
        for name in teammates:
            if name != sender:
                self.send(sender, name, content, "broadcast")
                count += 1
        return f"Broadcast to {count} teammates"
