"""Offer a queued background completion to the session's live native runtime before the host wakes it with a text turn.

The completion route (``run_notifications._inject_watch_notification``) turns a completion into an internal user-role
message. A running Claude or Codex turn can instead take it as non-user input (``send(external=True)``): it joins that
turn. Whatever does not join (an idle session, an ordinary Hermes turn, a stale pin) keeps the session-FIFO wake.
"""
from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from typing import Any

from agent.agent_runtime import Fate, SessionRef, live_native_session, send

logger = logging.getLogger(__name__)
_COMPLETIONS = frozenset({"async_delegation", "completion"})
_OFFERED_BOUND = 256


def live_session_agent(runner: Any, session_key: str) -> Any:
    """The live agent for this session key (cache first, then the running turn); never the pending sentinel."""
    from gateway.run import _AGENT_PENDING_SENTINEL, _cached_agent_for_hygiene
    agent = _cached_agent_for_hygiene(runner, session_key)
    if agent is None or agent is _AGENT_PENDING_SENTINEL:
        agent = (getattr(runner, "_running_agents", None) or {}).get(session_key)
    return None if agent is None or agent is _AGENT_PENDING_SENTINEL else agent


async def offer_native_completion(runner: Any, evt: dict, text: str, source: Any) -> bool:
    """True when a running native turn took this finished delegation or background process. Ticks, watch matches and
    interim failure notices stay on the host route, which words and categorises them."""
    if evt.get("type", "completion") not in _COMPLETIONS or not text or evt.get("task_failure_notice"):
        return False
    session_key = runner._session_key_for_source(source)
    agent = live_session_agent(runner, session_key)
    if agent is None or live_native_session(agent) is None:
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
