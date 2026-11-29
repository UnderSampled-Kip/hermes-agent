"""Non-controller async events a host offers to a live ``AgentRuntime`` session.

An event is something that happened elsewhere (a background task finished, a peer spoke), asserted by the HOST: the
runtimes frame it as automated input, never as the user's instruction, and the host keeps its identity (job, original
tool-use, sender, event id) in its own records. Controller guidance stays on ``steer``; consent stays on approvals.

``AsyncAdmission`` reports what the runtime did, not what the model later makes of it: JOINED / WOKEN mean the native
runtime took the event (a live turn, or its own idle processing), never that it was consumed or that any output
reached a person. Everything else leaves the host's existing completion route in charge.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class AsyncKind(str, Enum):
    TASK = "task"   # a launched job reports progress or a terminal state (correlated by task id / original tool-use id)
    PEER = "peer"   # a message from another session or agent, tied to no task


class AsyncDelivery(str, Enum):
    ACTIVE = "active"   # only at a boundary of the turn that is running now; never start processing
    WAKE = "wake"       # at that boundary if a turn is running, else let the runtime process it while idle, where it can


class AsyncOutcome(str, Enum):
    JOINED = "joined"            # accepted into the live native turn
    WOKEN = "woken"              # accepted; the runtime processes it on its own, output arrives as a typed autonomous event
    DEFERRED = "deferred"        # not now (no live native session, no idle owner, policy forbids a wake): host route stays
    UNSUPPORTED = "unsupported"  # this runtime has no non-controller ingress for the event: host route stays
    REFUSED = "refused"          # the runtime rejected it (closed, busy writer): host route stays


@dataclass(frozen=True)
class AsyncAdmission:
    outcome: AsyncOutcome
    reason: str = ""

    @property
    def accepted(self) -> bool:
        return self.outcome in {AsyncOutcome.JOINED, AsyncOutcome.WOKEN}


@dataclass(frozen=True)
class AsyncEvent:
    kind: AsyncKind
    event_id: str                    # host-stable identity; a runtime admits one id at most once
    source: str = ""                 # literal host sender (e.g. ``hermes:profile=p/session=s``); not authenticated by the model
    body: str = ""                   # progress text, task result, or the peer's message
    task_id: Optional[str] = None
    tool_use_id: Optional[str] = None   # the ORIGINAL launching call, on a terminal task event
    status: Optional[str] = None        # ``running`` for progress; anything else is terminal
    summary: Optional[str] = None
    source_name: Optional[str] = None
    delivery: AsyncDelivery = AsyncDelivery.WAKE

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "kind", AsyncKind(self.kind))
        except ValueError:
            raise ValueError(f"unknown async event kind {self.kind!r}") from None
        if not self.event_id:
            raise ValueError("async event needs a host-stable event_id")
        if self.kind is AsyncKind.TASK and not self.task_id:
            raise ValueError("a task event needs the host's task id")
        if self.kind is AsyncKind.PEER and not (self.source and self.body):
            raise ValueError("a peer event needs a sender and a message")

    @property
    def terminal(self) -> bool:
        return self.kind is AsyncKind.TASK and (self.status or "completed") != "running"


def _safe(value: object) -> str:
    """Field text that cannot open, close or forge an element (the CLI itself only defuses ``</system-reminder>``)."""
    return str(value if value is not None else "").replace("<", "&lt;")


def _attr(value: object) -> str:
    return _safe(value).replace('"', "&quot;")


def task_notification_text(event: AsyncEvent) -> str:
    """The native ``<task-notification>`` shape: a terminal event names the launching call, progress only the task id."""
    lines = ["<task-notification>", f"<task-id>{_safe(event.task_id)}</task-id>"]
    if event.terminal and event.tool_use_id:
        lines.append(f"<tool-use-id>{_safe(event.tool_use_id)}</tool-use-id>")
    lines.append(f"<status>{_safe(event.status or 'completed')}</status>")
    if event.summary:
        lines.append(f"<summary>{_safe(event.summary)}</summary>")
    if event.body:
        tag = "result" if event.terminal else "event"
        lines.append(f"<{tag}>{_safe(event.body)}</{tag}>")
    lines.append("</task-notification>")
    return "\n".join(lines)


def peer_message_text(event: AsyncEvent) -> str:
    name = f' from-name="{_attr(event.source_name)}"' if event.source_name else ""
    return f'<cross-session-message from="{_attr(event.source)}"{name}>{_safe(event.body)}</cross-session-message>'


def event_text(event: AsyncEvent) -> str:
    return task_notification_text(event) if event.kind is AsyncKind.TASK else peer_message_text(event)
