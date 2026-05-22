"""
hitl_store.py — Shared state for Human-in-the-Loop checkpoints.

Imported by both graph.py (to signal & wait) and api.py (to receive decisions).
Uses threading.Event so the graph node blocks in-place without LangGraph
checkpointer infrastructure.
"""
from __future__ import annotations
import threading
from typing import Dict, Any

# run_id → threading.Event  (set when manager submits a decision)
approval_events: Dict[str, threading.Event] = {}

# run_id → {"approval": "approved" | "rejected", "notes": str}
approval_decisions: Dict[str, Dict[str, Any]] = {}

# run_id → context data shown to the manager in the approval UI
interrupt_context: Dict[str, Dict[str, Any]] = {}


def request_approval(run_id: str, context: Dict[str, Any], timeout_seconds: int = 600) -> Dict[str, Any]:
    """
    Called from inside a graph node.  Blocks the calling thread until
    a manager submits a decision via the API (or the timeout fires).
    Returns the decision dict: {"approval": ..., "notes": ...}
    """
    event = threading.Event()
    approval_events[run_id] = event
    approval_decisions[run_id] = {}
    interrupt_context[run_id] = context

    triggered = event.wait(timeout=timeout_seconds)

    decision = approval_decisions.pop(run_id, {})
    approval_events.pop(run_id, None)
    interrupt_context.pop(run_id, None)

    if not triggered:
        # Timed out — auto-approve so the pipeline doesn't hang forever
        decision = {"approval": "auto_approved_timeout", "notes": f"Auto-approved after {timeout_seconds}s timeout."}

    return decision


def submit_decision(run_id: str, approval: str, notes: str = "") -> bool:
    """
    Called from the API endpoint.  Returns True if the run was found waiting.
    """
    if run_id not in approval_events:
        return False
    approval_decisions[run_id] = {"approval": approval, "notes": notes}
    approval_events[run_id].set()
    return True


def get_pending_context(run_id: str) -> Dict[str, Any] | None:
    """Returns interrupt context if the run is currently paused, else None."""
    return interrupt_context.get(run_id)
