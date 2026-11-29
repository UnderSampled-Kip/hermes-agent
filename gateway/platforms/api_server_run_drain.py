"""A Run's final parks it: the same rule as a delegated worker's final (``tools.delegate_worker``), on ``/v1/runs``.

A turn can end with native work still running: "tests are running, I'll report back". The session's agent stays cached and
that work finishes on its own, but a terminal Run would have closed its event stream, so the completion would reach nobody.
A completed Run whose runtime still owns work therefore stays open: it emits a non-terminal ``run.final`` and reads
``draining``, forwards the session's ``background.complete`` as ``run.background``, reports a long silence as ``run.silent``,
and goes terminal once the work ended and the runtime's reaction to it had its window.

A drain waits on work, not on a thread, so it is not active work: it never holds a restart (``active_agent_work_count``), it
ends when its process does, and a poller then reads ``drain.state == 'lost'``, never that the work finished. ``/stop`` ends
the work. Only a Run admitted through the session authority drains: a direct agent has nothing that outlives its turn.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger("gateway.platforms.api_server")

_POLL_S = 1.0
# The window a runtime's reaction to finished work gets; ``ClaudeCodeSession._close_if_released`` gives the same one.
_QUIET_S = 30.0
_BACKGROUND_TEXT_CHARS = 4_000


@dataclass(eq=False)
class Drain:
    agent: Any
    task: Any
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    stopping: bool = False
    reacted: bool = False  # the runtime spoke after its work ended: the window for that is over


def session_agent(self, run) -> Any:
    """The cached agent of the session this Run's admission ran on; None when it has none in this process."""
    from gateway.run_native_async import live_session_agent
    authority, _ref, row = run.admission
    live = authority.sessions.get(row["target_session_id"])
    route = getattr(live, "route", None)
    return live_session_agent(self.gateway_runner, route) if route else None


def _idle_seconds(agent: Any) -> Optional[float]:
    """How long the native session has been silent; None once it is gone or closed."""
    from agent.agent_runtime import get_runtime_for_agent, live_native_session
    session = live_native_session(agent)
    if session is None or getattr(session, "is_closed", False):
        return None
    return get_runtime_for_agent(agent).idle_seconds(agent)


def background_event(payload: dict[str, Any]) -> dict[str, Any]:
    """A native completion as Run event fields: identity and a bounded text, nothing of the runtime's internals."""
    text = str(payload.get("text") or "")
    return {"kind": payload.get("kind"), "task_id": payload.get("task_id"), "task_status": payload.get("task_status"),
            "text": text[:_BACKGROUND_TEXT_CHARS], "truncated": len(text) > _BACKGROUND_TEXT_CHARS}


async def _work_end(self, run, drain: Drain, pending: tuple[str, ...]) -> str:
    """``ended`` once nothing runs and any reaction had its window, ``stopped`` by ``/stop``, or ``lost``: the session
    went with work still listed, so that work was ended, and nobody may read that as finished."""
    from agent.agent_runtime import INACTIVITY_REPORT_S, close_runtime_sessions, pending_runtime_work
    from gateway.platforms.api_server_runs import _run_event
    reported = False
    while True:
        if drain.stopping:
            await asyncio.to_thread(close_runtime_sessions, drain.agent)
            return "stopped"
        idle = _idle_seconds(drain.agent)  # first: a closed session lists nothing, and that must not read as finished
        if idle is None:
            return "lost" if pending else "ended"
        now_pending = pending_runtime_work(drain.agent)
        if now_pending != pending:
            pending = now_pending
            self._set_run_status(run.run_id, "draining", pending_work=list(pending))
        if pending:
            drain.reacted = False
        if not pending and (drain.reacted or idle >= _QUIET_S):
            return "ended"
        if idle < INACTIVITY_REPORT_S:
            reported = False
        elif pending and not reported:  # reported, not ended: a build may be silent for hours, and the agent cache bounds this
            reported = True
            run.put_event(_run_event(run.run_id, "run.silent", idle_seconds=int(idle), pending_work=list(pending)))
        drain.wake.clear()
        with suppress(TimeoutError):
            await asyncio.wait_for(drain.wake.wait(), _POLL_S)


async def drain_run(self, run, *, output: Any, usage: Any, runtime: Any, missed_steer: Any = None) -> dict[str, Any]:
    """The fields of the terminal event of a Run whose turn completed: ``{}`` when no work remains, else after it ended."""
    from agent.agent_runtime import pending_runtime_work
    from gateway.platforms.api_server_runs import _run_event
    run_id = run.run_id
    agent = session_agent(self, run)
    pending = pending_runtime_work(agent) if agent is not None else ()
    if not pending:
        return {}
    drain = self._draining_runs[run_id] = Drain(agent, self._active_run_tasks.pop(run_id, None))
    state = {"state": "running", "since": time.time()}
    logger.info("run %s parked on %s", run_id, pending)
    self._set_run_status(run_id, "draining", output=output, usage=usage, runtime=runtime, pending_work=list(pending),
                         drain=state, last_event="run.final")
    run.put_event(_run_event(run_id, "run.final", output=output, usage=usage, runtime=runtime, pending_work=list(pending),
                             **({"pending_steer": missed_steer} if missed_steer else {})))
    try:
        ended = await _work_end(self, run, drain, pending)
    except asyncio.CancelledError:
        self._set_run_status(run_id, "draining", drain={**state, "state": "lost"})
        raise
    finally:
        self._draining_runs.pop(run_id, None)
    finished: dict[str, Any] = {"pending_work": [] if ended != "lost" else pending_runtime_work(agent) or list(pending),
                                "drain": {**state, "state": ended, "until": time.time()}}
    return {"status": "cancelled", **finished} if ended == "stopped" else finished


def background_arrived(self, run_id: str, payload: dict[str, Any]) -> None:
    drain = self._draining_runs.get(run_id)
    if drain is not None:
        drain.reacted = drain.reacted or payload.get("kind") == "autonomous_result"
        drain.wake.set()


def stop_drain(self, run_id: str) -> bool:
    drain = self._draining_runs.get(run_id)
    if drain is None:
        return False
    drain.stopping = True
    drain.wake.set()
    return True


def cancel_drains(self) -> set[str]:
    """The process is going and the work with it: each drain reads ``lost`` (``run.interrupted`` on its stream)."""
    run_ids = set(self._draining_runs)
    for drain in self._draining_runs.values():
        if drain.task is not None:
            drain.task.cancel()
    return run_ids


def overlay_drain(self, request, run_id: str, canonical: dict[str, Any], retained: dict[str, Any]) -> dict[str, Any]:
    """A canonical admission is terminal at the turn's final: what became of the work is this Run's. In memory while this
    process has it, else the durable row, where a drain left open by a dead owner is ``lost``."""
    from gateway.platforms.api_server_runs import TERMINAL_STATUSES, _owner_alive
    if "drain" not in retained and canonical["status"] in TERMINAL_STATUSES:
        with suppress(Exception):
            record = self._run_idempotency_store.status_for_run(self._run_idempotency_scope(request), run_id)
            stored = dict((record or {}).get("status") or {})
            if stored.get("drain", {}).get("state") == "running" and not _owner_alive(
                    int(record.get("owner_pid") or 0), int(record.get("owner_started") or 0)):
                stored["drain"] = {**stored["drain"], "state": "lost"}
                stored.update(status=canonical["status"], updated_at=time.time())
                self._run_idempotency_store.update_status(run_id, stored)
            if "drain" in stored:
                retained = stored if stored.get("status") != "draining" else {**stored, "status": canonical["status"]}
    if "drain" not in retained:
        return canonical
    status = retained.get("status") if retained.get("status") in TERMINAL_STATUSES | {"draining"} else canonical["status"]
    return {**canonical, "status": status, "drain": retained["drain"], "pending_work": retained.get("pending_work", [])}
