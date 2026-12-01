"""Offer a queued background completion to the session's running turn before the host wakes it with a text turn.

The completion route (``run_notifications._inject_watch_notification``) turns a completion into an internal user-role
message. A running turn can instead take it as non-user input (``send(external=True)``): it joins that turn. Whatever
does not join (an idle session, a stale pin) keeps the session-FIFO wake. Worker mail takes the same route, one delivery
per controller per watcher tick (``deliver_worker_mail``).
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Any, Optional

from agent.agent_runtime import Fate, SessionRef, live_native_session, send

logger = logging.getLogger(__name__)
_COMPLETIONS = frozenset({"async_delegation", "completion", "worker_message"})
_OFFERED_BOUND = 256


def live_session_agent(runner: Any, session_key: str) -> Any:
    """The live agent for this session key (cache first, then the running turn); never the pending sentinel."""
    from gateway.run import _AGENT_PENDING_SENTINEL, _cached_agent_for_hygiene
    agent = _cached_agent_for_hygiene(runner, session_key)
    if agent is None or agent is _AGENT_PENDING_SENTINEL:
        agent = (getattr(runner, "_running_agents", None) or {}).get(session_key)
    return None if agent is None or agent is _AGENT_PENDING_SENTINEL else agent


async def offer_native_completion(runner: Any, evt: dict, text: str, source: Any) -> bool:
    """True when a running turn took this worker's message or finished delegation, or a running native turn this
    finished background process. Ticks, watch matches and interim failure notices stay on the host route, which words
    and categorises them."""
    if (evt.get("type", "completion") not in _COMPLETIONS or not text or evt.get("task_failure_notice")
            or evt.get("status_notice")):  # a status check-in queues behind the running turn, never joins it
        return False
    session_key = runner._session_key_for_source(source)
    agent = live_session_agent(runner, session_key)
    if agent is None or (evt.get("type", "completion") == "completion" and live_native_session(agent) is None):
        return False
    owner = str(evt.get("parent_session_id") or "")
    if owner and owner != str(getattr(agent, "session_id", "") or ""):
        return False  # pinned to another conversation than the live one: the host route proves/refuses ownership
    identity = runner._completion_delivery_identity(evt)
    offered = vars(agent).setdefault("_offered_completions", OrderedDict())
    if identity in offered:
        return True  # a replay: the route is at-least-once and this session already took it
    fate = await asyncio.to_thread(send, SessionRef(agent), text, external=True)
    logger.info("Native completion for %s: %s", session_key, fate.value)
    if fate is Fate.MISSED:
        return False
    if identity is not None:
        offered[identity] = None
        while len(offered) > _OFFERED_BOUND:
            offered.popitem(last=False)
    return True


async def offer_running_turn(runner: Any, session_key: str, session_id: str, text: str) -> bool:
    """True when this conversation's running turn took ``text`` as non-user input. False keeps the caller's durable FIFO
    wake: the fallback is the row itself, and text a turn takes but never reads comes back as ``pending_external``."""
    agent = live_session_agent(runner, session_key)
    if agent is None or str(getattr(agent, "session_id", "") or "") != session_id:
        return False
    return await asyncio.to_thread(send, SessionRef(agent), text, external=True) is not Fate.MISSED


async def deliver_worker_mail(runner: Any, mail: list[dict]) -> None:
    """Every word each controller has waiting, as one delivery. What a platform refused waits for a later tick."""
    from terminal_backends.process_registry import process_registry
    groups: dict[tuple, list[dict]] = {}
    for evt in mail:
        runner._enrich_async_delegation_routing(evt)
        groups.setdefault((evt.get("session_key"), evt.get("parent_session_id")), []).append(evt)
    for group in groups.values():
        if any(evt.get("_watch_next_retry_at", 0) > time.monotonic() for evt in group):
            delivered = False
        else:
            async with runner._completion_event_scope(group[0]):
                delivered = await _deliver_group(runner, group)
            if delivered is False:
                runner._back_off_refused_completions(group)
        if delivered is False:
            for evt in group:
                process_registry.completion_queue.put(evt)


async def _deliver_group(runner: Any, group: list[dict]) -> Optional[bool]:
    first = group[0]
    parent = str(first.get("parent_session_id") or "")
    if parent and await runner._classify_completion_target(parent, str(first.get("session_key") or "")) == "terminal":
        return None  # /new or similar: the next conversation is not the one that asked
    from agent.completion_notices.rendering import format_process_notification
    return await runner._inject_watch_notification("\n\n".join(map(format_process_notification, group)), first)


async def close_released_and_flush(runner: Any) -> None:
    """Graceful stop: what released sessions still ran ends, the next boot reports that (``process_stopping``), and the
    window's mail goes out."""
    from agent.agent_runtime import close_released_runtimes
    from tools.delegate_worker import process_stopping
    from terminal_backends.process_registry import process_registry
    process_stopping()
    await asyncio.to_thread(close_released_runtimes)
    queued, mail = process_registry.completion_queue, []
    for evt in [queued.get_nowait() for _ in range(queued.qsize())]:
        if evt.get("type") == "worker_message":
            mail.append(evt)
        else:
            queued.put(evt)
    await deliver_worker_mail(runner, mail)
