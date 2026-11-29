"""Upward mail: what a background worker says reaches its controller, word for word.

Commentary and a native background result become ``worker_message`` events on the shared completion queue, held in memory
for the one tick of whichever surface drains it, then delivered through ``send`` whether the controller is busy or not,
so a crash can lose up to that tick. Finals and approvals keep their durable rows. A worker joined inside its controller's
tool call has no mailbox: nothing could read it, and its final is that call's result.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

_ROUTE_KEYS = ("session_key", "origin_ui_session_id", "origin_session_id", "parent_session_id")


def open_mailbox(child: Any, routing: dict[str, Any]) -> None:
    """Point this child's commentary and native background results at the session its final goes to."""
    from agent.subagents.background import _capture_routing_origin
    child._delegate_mail_route = {**{key: routing.get(key) for key in _ROUTE_KEYS}, **_capture_routing_origin()}
    child.show_commentary = True  # the user's display choice: a controller reads what was paid for
    child.interim_assistant_callback = lambda text, already_streamed=False: post(child, text)
    child._native_background_publish = lambda payload: post(child, payload.get("text"), about=_about(payload))
    child._native_background_lease_factory = lambda: WorkerLease(child)


class WorkerLease:
    """A worker's native background work outlives the turn that launched it. Its asks keep the answer that turn had, the
    worker's own approval policy, for as long as the worker is open; a session lease would need a surface a worker has
    none of. Refused once the worker closed, never borrowed from whoever is current."""
    timeout_s = None

    def __init__(self, child: Any):
        self.child, self.route = child, f"worker:{getattr(child, '_subagent_id', None)}"
        self.revoked = False

    def valid(self) -> bool:
        return not self.revoked and not getattr(self.child, "_delegate_closed", False)

    def revoke(self) -> None:
        self.revoked = True


def _about(payload: dict[str, Any]) -> str:
    status = payload.get("task_status")
    return f"background {payload.get('kind') or 'result'} {payload.get('task_id') or ''}{f' ({status})' if status else ''}".strip()


def post(child: Any, text: Optional[str], *, about: str = "") -> bool:
    """Queue ``text`` for this worker's controller; False when it has none."""
    return post_on(getattr(child, "_delegate_mail_route", None), getattr(child, "_subagent_id", None), text, about)


def post_on(route: Optional[dict[str, Any]], worker: Optional[str], text: Optional[str], about: str = "") -> bool:
    from agent.subagents.redaction import redact_child_text
    from terminal_backends.process_registry import process_registry
    text = redact_child_text(str(text or ""), force=False)
    if route is None or not text.strip():
        return False
    header = " — ".join(filter(None, (f"WORKER {worker}", about)))
    process_registry.completion_queue.put({
        "type": "worker_message", "event_id": uuid.uuid4().hex, "worker": worker, "text": f"[{header}]\n{text}", **route})
    return True
