"""
Plan Approval Protocol — request/approve workflow between lead and teammates.

Teammates submit plans via submit_plan; the lead approves or rejects
via review_plan.  Teammates block execution until approval arrives.

Also includes the shutdown protocol (request_shutdown / shutdown_response).

Derived from: s20_comprehensive/code.py (learn-claude-code)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from tandem_scholar.collaboration.message_bus import MessageBus


@dataclass
class ProtocolState:
    request_id: str
    type: str  # "shutdown" | "plan_approval"
    sender: str
    target: str
    status: str  # "pending" | "approved" | "rejected"
    payload: str = ""
    created_at: float = field(default_factory=time.time)


class ProtocolManager:
    """
    Manages pending protocol requests (shutdown, plan approval).

    Response messages are matched by request_id to prevent cross-request
    approval mistakes.
    """

    def __init__(self) -> None:
        self._pending: dict[str, ProtocolState] = {}

    def new_request_id(self) -> str:
        return f"req_{random.randint(0, 999_999):06d}"

    # -- create requests ----------------------------------------------------
    def request_shutdown(self, bus: MessageBus, target: str) -> str:
        req_id = self.new_request_id()
        self._pending[req_id] = ProtocolState(
            request_id=req_id,
            type="shutdown",
            sender="lead",
            target=target,
            status="pending",
        )
        bus.send(
            "lead",
            target,
            "Please shut down.",
            "shutdown_request",
            {"request_id": req_id},
        )
        return f"Shutdown request {req_id} sent to '{target}'"

    def submit_plan(self, bus: MessageBus, from_name: str, plan: str) -> str:
        req_id = self.new_request_id()
        self._pending[req_id] = ProtocolState(
            request_id=req_id,
            type="plan_approval",
            sender=from_name,
            target="lead",
            status="pending",
            payload=plan,
        )
        bus.send(
            from_name,
            "lead",
            plan,
            "plan_approval_request",
            {"request_id": req_id},
        )
        return f"Plan submitted ({req_id})"

    # -- review -------------------------------------------------------------
    def review_plan(self, bus: MessageBus, request_id: str, approve: bool, feedback: str = "") -> str:
        state = self._pending.get(request_id)
        if not state:
            return f"Request {request_id} not found"

        state.status = "approved" if approve else "rejected"
        bus.send(
            "lead",
            state.sender,
            feedback or ("Approved" if approve else "Rejected"),
            "plan_approval_response",
            {"request_id": request_id, "approve": approve},
        )
        return f"Plan {'approved' if approve else 'rejected'}"

    # -- match responses ----------------------------------------------------
    def match_response(self, response_type: str, request_id: str, approve: bool) -> None:
        """Route an incoming response to the correct pending request."""
        state = self._pending.get(request_id)
        if not state:
            return
        if state.type == "shutdown" and response_type != "shutdown_response":
            return
        if state.type == "plan_approval" and response_type != "plan_approval_response":
            return
        state.status = "approved" if approve else "rejected"

    def get_state(self, request_id: str) -> ProtocolState | None:
        return self._pending.get(request_id)

    def remove(self, request_id: str) -> None:
        self._pending.pop(request_id, None)
