"""Opt-in routing of a gateway turn's completed commentary messages to a plugin-owned destination.

Mechanism only: no destination, platform, model or policy is named here. A plugin holding the
``gateway.turn_output_route`` capability registers ``turn_output_route`` middleware; the gateway asks it
once per turn, with the turn's explicit host facts, whether this conversation is bound to a destination.
A ``TurnOutputRoute`` answer diverts every COMPLETED commentary message of that turn (the assistant text that
accompanies tool calls) to the route, exactly once each, and withholds the turn's incremental platform
preview so no commentary reaches the origin chat first. The final reply, its silence rule and the turn's
terminal event are untouched; a turn with no answer behaves exactly as before.

The route decides from the facts it is given (``session_key`` identifies the bound conversation), never from
the text of a reply. A failed delivery is logged and dropped; it never falls back to the origin chat.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

__all__ = ["TurnOutputRoute", "CommentarySegment", "RoutedCommentary", "resolve_turn_output_route"]


@dataclass(frozen=True)
class CommentarySegment:
    """One completed commentary message. ``key`` is stable and unique per (turn, segment): a sink that keeps an
    idempotency record can use it to make a replayed delivery a no-op."""

    text: str
    key: str
    turn_id: str
    index: int
    route_id: str
    session_key: str
    session_id: Optional[str] = None


@dataclass(frozen=True)
class TurnOutputRoute:
    """What a plugin answers with. ``commentary(segment)`` runs on the agent's thread, once per completed
    commentary message, and must return promptly; a truthy return means the destination committed it."""

    route_id: str
    commentary: Callable[[CommentarySegment], Any]


class RoutedCommentary:
    """Per-turn dispatcher: numbers segments, delivers each once, never raises into the agent."""

    def __init__(self, route: TurnOutputRoute, *, session_key: str, session_id: Optional[str]) -> None:
        self.route, self.session_key, self.session_id = route, session_key, session_id
        self.turn_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._next = 0
        self.committed = 0
        self.dropped = 0

    def deliver(self, text: str) -> bool:
        text = str(text or "")
        if not text.strip():
            return False
        with self._lock:
            index, self._next = self._next, self._next + 1
        segment = CommentarySegment(
            text=text, key=f"{self.turn_id}:{index}", turn_id=self.turn_id, index=index,
            route_id=self.route.route_id, session_key=self.session_key, session_id=self.session_id)
        try:
            accepted = bool(self.route.commentary(segment))
        except Exception:
            logger.warning("turn output route %s: commentary delivery raised (segment %s dropped)",
                           self.route.route_id, segment.key, exc_info=True)
            accepted = False
        with self._lock:
            if accepted:
                self.committed += 1
            else:
                self.dropped += 1
        if not accepted:
            logger.warning("turn output route %s: commentary segment %s was not committed; it is not sent to the "
                           "origin chat", self.route.route_id, segment.key)
        return accepted


def resolve_turn_output_route(*, session_key: Optional[str], session_id: Optional[str], platform: str,
                              chat_id: Any, thread_id: Any, display_kind: Optional[str]) -> Optional[RoutedCommentary]:
    """The turn's dispatcher, or ``None`` (the unchanged path). First valid answer wins; resolvers that raise,
    time out of grant, or answer anything but a ``TurnOutputRoute`` are ignored."""
    if not session_key:
        return None  # no explicit conversation identity: nothing can be bound
    from hermes_cli.middleware import TURN_OUTPUT_ROUTE_MIDDLEWARE
    from hermes_cli.plugins import has_middleware, invoke_middleware

    try:
        if not has_middleware(TURN_OUTPUT_ROUTE_MIDDLEWARE):
            return None
        answers = invoke_middleware(
            TURN_OUTPUT_ROUTE_MIDDLEWARE, session_key=session_key, session_id=session_id, platform=platform,
            chat_id=None if chat_id is None else str(chat_id),
            thread_id=None if thread_id is None else str(thread_id), display_kind=display_kind)
    except Exception:
        logger.warning("turn output route resolution failed; turn keeps its normal output", exc_info=True)
        return None
    for answer in answers:
        if isinstance(answer, TurnOutputRoute) and callable(answer.commentary) and answer.route_id:
            return RoutedCommentary(answer, session_key=session_key, session_id=session_id)
        logger.warning("turn_output_route middleware answered %s, not a TurnOutputRoute; ignored", type(answer).__name__)
    return None
