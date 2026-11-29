"""The Hermes turn a native runtime's background work keeps answering as.

A native sub-agent (Claude task, Codex subagent thread) outlives the foreground turn that launched it, yet when it
later asks for consent or a host tool the answer must still come from that turn's profile, session and approval
surface, never from whichever turn is current. ``HostScope`` is that turn's identity, captured while it is live;
a background lease (``gateway/session_background_lease.py``) is its approval fence once the turn has ended.
"""
from __future__ import annotations

import contextvars
import dataclasses
import threading
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(eq=False)
class HostScope:
    """What a foreground Hermes turn ran as: its approval callback, thread-local prompt callbacks, activity
    heartbeat and ContextVars (profile/session identity). Native work started in that turn keeps answering as that
    turn, whichever turn is current when the runtime later asks."""
    approval_callback: Callable[..., str] | None
    thread_callbacks: Any
    activity_callback: Any
    context: contextvars.Context
    tid: int
    settled: bool = False
    lease_factory: Callable[[], Any] | None = None  # opens a worker's session lease while this turn is live
    # Set only on the view of a launching turn that has ended, for its worker: the lease's own approval key.
    lease: Any = None
    approval_key: str | None = None


def capture_host_scope(approval_callback: Callable[..., str] | None,
                       lease_factory: Callable[[], Any] | None) -> HostScope:
    """Snapshot the CALLING (foreground turn) thread's scope."""
    from tools.environments.base import get_activity_callback
    from tools.thread_context import capture_thread_callbacks
    return HostScope(
        approval_callback=approval_callback, thread_callbacks=capture_thread_callbacks(),
        activity_callback=get_activity_callback(), context=contextvars.copy_context(),
        tid=threading.get_ident(), lease_factory=lease_factory)


def work_owner(scope: HostScope, lease: Any = None) -> HostScope | None:
    """Who answers for native work launched by ``scope``: that turn while it is live; once it has ended only the work's
    own still-valid session lease, answering on the lease's approval key; otherwise nobody (the ask is refused, never
    borrowed by whichever foreground turn is current)."""
    if not scope.settled:
        return scope
    if lease is not None and lease.valid():
        return dataclasses.replace(scope, lease=lease, approval_key=lease.route)
    return None


def ask_as_scope(scope: HostScope, command: str, description: str) -> str:
    """Run ``scope``'s approval callback on THIS thread as that turn: its ContextVars, thread-local prompt callbacks
    and heartbeat, answering on the lease's own approval key once the launching turn has ended. Blocking; a
    thread-interrupt flag set on this thread ends the wait fail-closed (the callback's own contract)."""
    from tools.environments.base import get_activity_callback, set_activity_callback
    from tools.thread_context import propagate_snapshot_to_thread

    def _run() -> str:
        if scope.approval_key:
            from tools.approval_context import set_current_session_key
            set_current_session_key(scope.approval_key)
        prior_activity_cb = get_activity_callback()
        set_activity_callback(scope.activity_callback)
        try:
            return scope.approval_callback(command, description, allow_permanent=False)
        finally:
            set_activity_callback(prior_activity_cb)

    return propagate_snapshot_to_thread(_run, scope.context, scope.thread_callbacks)()


def scoped_worker(scope: HostScope | None, fn: Callable[[], Any]) -> tuple[Callable[[], Any], Callable[[str], None]]:
    """``fn`` wrapped to run on a pooled worker thread AS ``scope`` (default: a copy of the caller's context), plus
    ``relay(reason)``, which sets that worker's interrupt flag while it is still running.

    The worker gets the turn's ContextVars, thread-local prompt callbacks and activity heartbeat, not whatever the
    native handler's own context or the current turn holds. It acts for the scope's foreground thread while that turn
    is live, because ``/stop`` sets the interrupt flag of THAT thread and a wait polls the flag of ITS OWN thread; a
    native-session interrupt that never set a thread flag is relayed onto the worker instead."""
    from tools.interrupt import acting_for_tid, set_interrupt
    from tools.environments.base import get_activity_callback, set_activity_callback
    from tools.thread_context import propagate_snapshot_to_thread
    worker, guard = {}, threading.Lock()
    context = scope.context if scope is not None else contextvars.copy_context()

    def relay(reason: str) -> None:
        # Never flag a worker that already left: to_thread workers are pooled, so a flag set after the worker's
        # cleanup would stay behind and interrupt an unrelated later call on that thread.
        with guard:
            if worker.get("tid") is not None and not worker.get("done"):
                set_interrupt(True, worker["tid"], reason=reason)

    def _run() -> Any:
        tid = worker["tid"] = threading.get_ident()
        # A settled turn's thread id may be reused by an unrelated thread: only a live turn is acted for.
        acting_for_tid.set(scope.tid if scope is not None and not scope.settled else None)
        prior_activity_cb = get_activity_callback()
        set_activity_callback(scope.activity_callback if scope is not None else None)
        if scope is not None and scope.approval_key:
            # A native worker's lease answers on its own approval key, not on the launching turn's.
            from tools.approval_context import set_current_session_key
            set_current_session_key(scope.approval_key)
        try:
            return fn()
        finally:
            # The worker owns its flag: the outer coroutine may be cancelled while this still runs.
            with guard:
                worker["done"] = True
                set_interrupt(False, tid)
            set_activity_callback(prior_activity_cb)

    return propagate_snapshot_to_thread(_run, context, scope.thread_callbacks if scope is not None else None), relay
