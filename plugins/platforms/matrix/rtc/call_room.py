"""A Matrix room while a call is connected in it: what was said joins the room's session, texts wait for Kip.

One session per room. Both sides of the call are recorded in it as they happen (``SessionDB.append_observed_message``):
the caller's words as user messages, the voice's spoken words (its paraphrases of Kip's answers included) as assistant
messages, each with ``origin: spoken`` in its per-message metadata. A delegation is the room's session taking its turn
on the caller's latest words: those words are that turn's own user message, never recorded twice.

Texts typed in the room during the call are held: no turn and no read receipt. The voice gets a short preview; Kip
reads a held text with ``matrix_messages`` (which sends its read receipt). At hang-up whatever is still unread reaches
Kip together with the call's end, in one turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

SPOKEN_ORIGIN = "spoken"
CALL_ENDED_TEXT = "call:ended"  # the call-end event in a turn's text, as a reaction is "reaction:added:<emoji>"
CALL_RINGING_TEXT = "call:ringing"  # the ring event, the wake of the turn in which Kip may brief the voice
PREVIEW_CHARS = 120
MAX_HELD = 200


@dataclass
class Utterance:
    role: str  # "user" (the caller) or "assistant" (the voice)
    text: str
    utterance_id: str
    call_id: str


@dataclass
class Held:
    event: Any  # the text's MessageEvent, exactly as it would have been admitted
    read: bool = False


@dataclass
class _Room:
    exchange: list[Utterance] = field(default_factory=list)  # the current caller/voice exchange, not yet recorded
    unrecorded: list[Utterance] = field(default_factory=list)  # closed exchanges waiting for the session's lease
    held: list[Held] = field(default_factory=list)


def preview(event: Any) -> dict[str, Any]:
    """The structured preview of a held text (the consumer shapes it into the voice's realtime item)."""
    first = next((line.strip() for line in str(event.text or "").splitlines() if line.strip()), "")
    return {"id": str(event.message_id or ""), "sender": str(event.user_id or ""),
            "name": str(event.user_name or event.user_id or ""), "text": first[:PREVIEW_CHARS],
            "truncated": len(first) > PREVIEW_CHARS or len(str(event.text or "").strip()) > len(first)}


PREVIEW_TYPE = "matrix_text"


def preview_content(preview: dict[str, Any]) -> str:
    """How the voice model sees a held text: the one place its shape is decided (tailor here). It reaches the model as
    quiet context (the backend's ``thinking``); no wording of ours goes with it."""
    import json
    return json.dumps({"type": PREVIEW_TYPE, "from": preview.get("name") or preview.get("sender") or "",
                       "preview": preview.get("text") or "", "truncated": bool(preview.get("truncated"))},
                      ensure_ascii=False)


class CallRooms:
    """The adapter's call-mode state, by room. ``record`` / ``flush`` need the gateway runner (its session store and
    SessionDB); without one (a bare adapter) nothing is recorded."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self._rooms: dict[str, _Room] = {}

    def _room(self, room_id: str) -> _Room:
        return self._rooms.setdefault(room_id, _Room())

    # ── what was said ───────────────────────────────────────────────────────────────────────────────
    async def record(self, room_id: str, call_id: str, role: str, text: str, utterance_id: str) -> None:
        room = self._room(room_id)
        if role == "user" and room.exchange and room.exchange[-1].role == "assistant":
            room.unrecorded.extend(room.exchange)  # the voice answered: that exchange is closed
            room.exchange = []
        uid = utterance_id or f"{len(room.unrecorded) + len(room.exchange)}"
        room.exchange.append(Utterance(role, text, uid, call_id))
        await self.flush(room_id)

    def take_request(self, room_id: str) -> str:
        """The caller's words of the current exchange, taken as a delegated turn's user message (not recorded again)."""
        room = self._room(room_id)
        words = [u.text for u in room.exchange if u.role == "user"]
        room.exchange = [u for u in room.exchange if u.role != "user"]
        return "\n".join(words)

    async def flush(self, room_id: str, *, everything: bool = False) -> None:
        """Record what is ready, in order. A turn holding the session's lease refuses the write: the rest waits
        for the next flush (the turn's end, the next utterance, the hang-up)."""
        room = self._room(room_id)
        if everything:
            room.unrecorded.extend(room.exchange)
            room.exchange = []
        if not room.unrecorded:
            return
        runner = getattr(self.adapter, "gateway_runner", None)
        db = getattr(runner, "_session_db", None)
        if runner is None or db is None:
            return
        try:
            source = await self.adapter._rtc_room_source(room_id)
            import asyncio
            entry = await asyncio.to_thread(runner.session_store.get_or_create_session, source, touch_activity=False)
        except Exception as exc:
            logger.warning("Matrix RTC: no session to record the call in %s: %s", room_id, exc)
            return
        while room.unrecorded:
            u = room.unrecorded[0]
            try:
                await db.append_observed_message(entry.session_id, f"rtc:{u.call_id}:{u.utterance_id}", u.role, u.text,
                                                 {"origin": SPOKEN_ORIGIN, "call_id": u.call_id})
            except Exception as exc:  # most often a turn holds the lease: retried at the next flush
                logger.debug("Matrix RTC: call utterance deferred (%s)", exc)
                return
            room.unrecorded.pop(0)

    # ── held texts ──────────────────────────────────────────────────────────────────────────────────
    def hold(self, room_id: str, event: Any) -> dict[str, Any]:
        room = self._room(room_id)
        room.held.append(Held(event))
        del room.held[:-MAX_HELD]
        return preview(event)

    def listing(self, room_id: str) -> list[dict[str, Any]]:
        return [{**preview(h.event), "read": h.read} for h in self._room(room_id).held]

    def read(self, room_id: str, ids: Optional[list[str]] = None) -> list[Held]:
        """The held texts ``ids`` (all unread when omitted), marked read."""
        wanted, held = set(ids or ()), self._room(room_id).held
        found = [h for h in held if h.event.message_id in wanted] if wanted else [h for h in held if not h.read]
        for h in found:
            h.read = True
        return found

    def release(self, room_id: str) -> list[Any]:
        """At hang-up: the unread held texts' events, oldest first; the room leaves call mode."""
        room = self._rooms.get(room_id)
        if room is None:
            return []
        unread, room.held = [h.event for h in room.held if not h.read], []
        if not room.exchange and not room.unrecorded:
            self._rooms.pop(room_id, None)
        return unread

    def pending_utterances(self, room_id: str) -> int:
        room = self._rooms.get(room_id)
        return len(room.unrecorded) + len(room.exchange) if room else 0
