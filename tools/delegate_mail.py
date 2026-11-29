"""Upward mail: what a background worker says reaches its controller, word for word.

Commentary and a native background result become ``worker_message`` events on the shared completion queue, held in memory
for the one tick of whichever surface drains it, then delivered through ``send`` whether the controller is busy or not,
so a crash can lose up to that tick. Finals and approvals keep their durable rows. With
``delegation.worker_commentary_wakes: false`` commentary is not mail: it neither reaches nor wakes the controller. A
worker joined inside its controller's tool call has no mailbox: nothing could read it, and its final is that call's
result.

The same rules hold at every level. An event whose controller is itself a worker carries ``controller_worker``, and
``flush_worker_events`` takes it into that worker's running turn or a new turn on its live child. One with no process
goes on up to whoever controls it, marked ``meant_for``. A controller at the root is its surface's to deliver; a human
above that gets ordinary output, with no mailbox and no wake.
"""

from __future__ import annotations

import contextlib
import contextvars
import uuid
from queue import Empty
from typing import Any, Optional

_ROUTE_KEYS = ("session_key", "origin_ui_session_id", "origin_session_id", "parent_session_id", "controller_worker")


def open_mailbox(child: Any, routing: dict[str, Any]) -> None:
    """Point this child's commentary and native background results at the session its final goes to."""
    from agent.subagents.background import _capture_routing_origin
    from agent.subagents.config import _get_worker_commentary_wakes
    child._delegate_mail_route = {**{key: routing.get(key) for key in _ROUTE_KEYS}, **_capture_routing_origin()}
    child._delegate_run_context = contextvars.copy_context()  # what a later wake of this worker runs in (``_delegate_context`` is the task brief)
    if _get_worker_commentary_wakes():  # off: commentary stays the worker's; its final, asks and results still go up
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


def flush_worker_events(queue: Any) -> None:
    """Every surface's tick: what is addressed to a worker goes to it, and the rest stays for that surface."""
    groups: dict[str, list[dict]] = {}
    for evt in _take_all(queue):
        if evt.get("controller_worker"):
            groups.setdefault(evt["controller_worker"], []).append(evt)
        else:
            queue.put(evt)
    for worker, events in groups.items():
        context = _context_of(worker)
        (context.copy().run if context is not None else _call)(_deliver_to_worker, worker, events, queue)


def _call(fn: Any, *args: Any) -> Any:
    return fn(*args)


def _take_all(queue: Any) -> list[dict]:
    taken = []
    with contextlib.suppress(Empty):
        while True:
            taken.append(queue.get_nowait())
    return taken


def _context_of(worker: str) -> Optional[contextvars.Context]:
    """The scope a live controller runs in: its profile and session, whichever thread is ticking."""
    from tools.delegate_worker import live_agent
    return getattr(live_agent(worker), "_delegate_run_context", None)


def _deliver_to_worker(worker: str, events: list[dict], queue: Any) -> None:
    """Into its running turn, or a new turn on its live child. A final is settled only once something took it."""
    from agent.agent_runtime import Fate, send
    from agent.subagents.background import claim_event_delivery, complete_event_delivery, release_event_delivery
    from tools.delegate_worker import controller_ref, next_controller
    from agent.completion_notices.rendering import format_process_notification
    claimed = [(evt, claim) for evt in events if (claim := claim_event_delivery(evt, f"worker:{worker}")) is not None]
    if not claimed:
        return
    text = "\n\n".join(filter(None, (format_process_notification(evt) for evt, _claim in claimed)))
    fate = send(controller_ref(worker), text, external=True)
    for evt, claim in claimed:
        (complete_event_delivery if fate is not Fate.MISSED else release_event_delivery)(evt, claim)
    if fate is Fate.MISSED:
        controlled_by = next_controller(worker)  # None: it may still take this next tick
        for evt, _claim in claimed:
            queue.put(evt if controlled_by is None else {
                **evt, "meant_for": evt.get("meant_for") or worker, "controller_worker": controlled_by[0]})


def go_around(child: Any, text: str) -> None:
    """Text a turn ended without reading: back through this worker's own mailbox, so it wakes for it."""
    from terminal_backends.process_registry import process_registry
    route = getattr(child, "_delegate_mail_route", None) or {}
    process_registry.completion_queue.put({
        "type": "worker_message", "event_id": uuid.uuid4().hex, "text": text, **route,
        "controller_worker": getattr(child, "_subagent_id", None)})
