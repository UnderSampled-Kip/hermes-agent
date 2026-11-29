"""Offer a queued background completion to the session's live native runtime before the host wakes it with a text turn.

The completion route (``run_notifications._inject_watch_notification``) used to turn every completion into an internal
user-role message. A live Claude or Codex session can instead take the completion as automated, non-controller input
(``AgentRuntime.admit_async_event``). Only a runtime that actually takes it short-circuits the host route; deferred,
refused and unsupported outcomes (ordinary Hermes included) leave the existing session-FIFO wake exactly as it was.

Delivery policy: a local viewer session (Desktop/TUI) shows a woken session's autonomous output as a typed
``background.complete``, so it may wake an idle session. A messaging chat has no consumer for that event, so there the
event only joins a turn that is already running (its answer rides that turn's reply); otherwise the host wake runs.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

from agent.agent_runtime import admit_async_event
from agent.runtime_async_events import AsyncAdmission, AsyncDelivery, AsyncEvent, AsyncKind

logger = logging.getLogger(__name__)
_COMPLETIONS = frozenset({"async_delegation", "completion"})


def _event_id(runner: Any, evt: dict) -> str:
    identities = evt.get("_automation_identities")
    if isinstance(identities, list) and identities:
        return "|".join(str(item) for item in identities)
    identity = runner._completion_delivery_identity(evt)
    if identity is not None:
        return json.dumps(identity, separators=(",", ":"))
    return f"{evt.get('type', 'completion')}:{evt.get('delegation_id') or evt.get('session_id') or ''}"


def completion_async_event(runner: Any, evt: dict, text: str, source: Any, session_key: str) -> Optional[AsyncEvent]:
    """The task event for a finished async delegation or background process; None for ticks, watch matches and
    anything else that stays on the host route. ``text`` is the model-visible notification the host would have sent."""
    kind = evt.get("type", "completion")
    if kind not in _COMPLETIONS or not text or evt.get("task_failure_notice"):
        return None  # an interim failure notice is a diagnostic the host route words and categorises
    if kind == "async_delegation":
        from tools.process_registry_notifications import async_delegation_display_text
        task_id, status = evt.get("delegation_id"), str(evt.get("status") or "completed")
        summary = async_delegation_display_text(evt)
    else:
        task_id = evt.get("session_id")
        status = "completed" if str(evt.get("exit_code", "0")) == "0" else "failed"
        summary = f"Background process {task_id} {status}"
    if not task_id:
        return None
    from gateway.config import Platform
    profile = getattr(source, "profile", None) or "default"
    return AsyncEvent(
        kind=AsyncKind.TASK, event_id=_event_id(runner, evt), source=f"hermes:profile={profile}/session={session_key}",
        task_id=str(task_id), tool_use_id=evt.get("tool_call_id") or None, status=status, summary=summary, body=text,
        delivery=AsyncDelivery.WAKE if getattr(source, "platform", None) == Platform.LOCAL else AsyncDelivery.ACTIVE)


def live_session_agent(runner: Any, session_key: str) -> Any:
    """The live agent for this session key (cache first, then the running turn); never the pending sentinel."""
    from gateway.run import _AGENT_PENDING_SENTINEL, _cached_agent_for_hygiene
    agent = _cached_agent_for_hygiene(runner, session_key)
    if agent is None or agent is _AGENT_PENDING_SENTINEL:
        agent = (getattr(runner, "_running_agents", None) or {}).get(session_key)
    return None if agent is None or agent is _AGENT_PENDING_SENTINEL else agent


async def offer_native_async_event(runner: Any, evt: dict, text: str, source: Any) -> Optional[AsyncAdmission]:
    """The runtime's admission of this completion, or None when it is not offerable here (the host route runs)."""
    session_key = runner._session_key_for_source(source)
    event = completion_async_event(runner, evt, text, source, session_key)
    if event is None:
        return None
    agent = live_session_agent(runner, session_key)
    if agent is None:
        return None
    owner = str(evt.get("parent_session_id") or "")
    if owner and owner != str(getattr(agent, "session_id", "") or ""):
        return None  # pinned to another conversation than the live one: the host route proves/refuses ownership
    admission = await asyncio.to_thread(admit_async_event, agent, event)
    logger.info("Native async event %s for %s: %s%s", event.event_id[:48], session_key, admission.outcome.value,
                f" ({admission.reason})" if admission.reason else "")
    return admission
