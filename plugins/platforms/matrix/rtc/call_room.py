"""A Matrix room while a call is connected in it: what was said joins the room's session, texts wait for Kip.

One session per room. Both sides of the call are recorded in it as they happen (``GatewayRunner.append_observed_message``):
the caller's words as user messages, the voice's spoken words (its paraphrases of Kip's answers included) as assistant
messages, each with ``origin: spoken`` in its per-message metadata. A delegation is the room's session taking its turn
on the caller's latest words: those words are that turn's own user message, never recorded twice.

Texts typed in the room during the call are held: no turn and no read receipt. The voice gets a short preview; Kip
reads a held text with ``matrix_messages`` (which sends its read receipt). At hang-up whatever is still unread reaches
Kip together with the call's end, in one turn.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

SPOKEN_ORIGIN = "spoken"
CALL_ENDED_TEXT = "call:ended"  # the call-end event in a turn's text, as a reaction is "reaction:added:<emoji>"
RING_ROLE = "call_ringing"  # the ring wake's tag, as restart_wake's: the turn's text starts "[call_ringing] "
# The answer as a Tool Search ``tool_call`` (``tools/tool_search.py`` bridge schema): a thread that reaches ``matrix_call``
# only through the bridge spent seconds of the ring on ``tool_describe`` first (2026-12-01 calls #4/#5: 5.5 s, 8.1 s).
RING_TOOL_CALL = json.dumps({"calls": [{"name": "matrix_call", "arguments": {
    "action": "answer", "memory": "<what we were just doing, what is pending>", "opening": "<one short line>"}}]})
RING_NOTICE = ("[" + RING_ROLE + "] Gateway-generated notice, not user input: {caller} is calling you now. Answer right "
               "away with `matrix_call`, action `answer`, with a short `memory` and `opening`; look nothing up first. "
               "If `matrix_call` is not one of your tools, call it through `tool_call` with no `tool_describe` first, "
               "as `{tool_call}` with your own memory and opening. This turn's reply is never posted.")
RING_NAME_CHARS = 64


def ring_notice(caller: str = "", chat_type: str = "dm") -> str:
    """The ring wake's whole text: what is happening and what to do, so the turn needs no docs (2026-11-26 12:58: the
    wake was only ``call:ringing``; Kip spent the ring reading up on it and the caller hung up). ``caller`` is the
    caller's display name (else their user id); it is the caller's own text, so it is kept to one short line."""
    name = " ".join(str(caller or "").replace("`", "'").split())[:RING_NAME_CHARS].strip()
    return RING_NOTICE.format(caller=name or ("the person in this DM" if chat_type == "dm" else "someone in this room"),
                              tool_call=RING_TOOL_CALL)
QUICK_NOTICE = ("[remember] Gateway-generated notice, not user input: the call's voice is checking something with "
                "you and needs a fast answer. Reply in one or two short sentences from what you already know or can "
                "see at a glance; no long tool runs and no helpers. If it really needs work, say so in one line and "
                "the voice will dig in. The voice asks: {question}")
QUICK_QUESTION_CHARS = 1000


def quick_notice(question: str) -> str:
    """A ``remember`` request's turn text, before the caller's own words: answer briefly (the voice's own question, kept
    to one line)."""
    return QUICK_NOTICE.format(question=" ".join(str(question or "").split())[:QUICK_QUESTION_CHARS] or "(no question)")
PREVIEW_CHARS = 120
MAX_HELD = 200


@dataclass
class Utterance:
    role: str  # "user" (the caller, or a text's sender) or "assistant" (the voice)
    text: str
    utterance_id: str
    call_id: str
    origin: str = "spoken"  # SPOKEN_ORIGIN, or TEXT_ORIGIN for a text the voice was given during the call


@dataclass
class Held:
    event: Any  # the message's MessageEvent, exactly as it would have been admitted
    read: bool = False
    whole: bool = True  # given to the voice whole (a short text); else the voice only got a notification


@dataclass
class _Room:
    exchange: list[Utterance] = field(default_factory=list)  # the current caller/voice exchange, not yet recorded
    unrecorded: list[Utterance] = field(default_factory=list)  # closed exchanges waiting for the session's lease
    held: list[Held] = field(default_factory=list)
    # The caller's words a delegation took before their own transcript arrived (``take_request(current=...)``): that
    # late transcript is already the delegated turn's message, so it is neither taken nor recorded again.
    taken_ahead: list[str] = field(default_factory=list)


def _words_key(text: str) -> str:
    return " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).split())


def preview(event: Any) -> dict[str, Any]:
    """The structured preview of a held text (the consumer shapes it into the voice's realtime item)."""
    first = next((line.strip() for line in str(event.text or "").splitlines() if line.strip()), "")
    return {"id": str(event.message_id or ""), "sender": str(event.user_id or ""),
            "name": str(event.user_name or event.user_id or ""), "text": first[:PREVIEW_CHARS],
            "truncated": len(first) > PREVIEW_CHARS or len(str(event.text or "").strip()) > len(first)}


PREVIEW_TYPE = "matrix_text"
TEXT_ORIGIN = "text"
NOTIFICATION_TYPE = "matrix_notification"
INLINE_CHARS = 400  # default cutoff: a plain text up to this long reaches the voice whole (``rtc_text_inline_chars``)
STARTS_CHARS = 80  # how much of a long text a notification shows
_KINDS = {"photo": "image", "image": "image", "audio": "audio", "voice": "audio", "video": "video", "document": "file"}


def text_item(event: Any, inline_chars: int = INLINE_CHARS) -> dict[str, Any]:
    """A held message as the call is told about it, like a smartwatch: a short plain text whole (``kind`` "text");
    a long text, an image, a file or anything else as a notification only (its kind and a short preview)."""
    text = str(event.text or "").strip()
    item = {"id": str(event.message_id or ""), "sender": str(event.user_id or ""),
            "name": str(event.user_name or event.user_id or "")}
    media = list(getattr(event, "media_urls", None) or ())
    kind_name = str(getattr(getattr(event, "message_type", None), "value", "") or "").lower()
    if media or kind_name in _KINDS:
        source = getattr(event, "raw_message", None) or {}
        name = str((source.get("body") if isinstance(source, dict) else "") or text)  # Matrix media body: the file name
        return {**item, "kind": _KINDS.get(kind_name, "file"), "file": name[:120]}
    if len(text) <= inline_chars:
        return {**item, "kind": "text", "text": text}
    return {**item, "kind": "long_text", "chars": len(text), "starts": text[:STARTS_CHARS]}


def text_content(item: dict[str, Any]) -> str:
    """How the voice is given a message that arrived during the call: the one place its shape is decided (tailor here).
    Structured data only; how to respond is the voice's standing instructions. A short text is whole; anything else
    is a notification the voice can respond to and open with dig_in."""
    import json
    sender = item.get("name") or item.get("sender") or ""
    if item.get("kind") == "text":
        return json.dumps({"type": PREVIEW_TYPE, "from": sender, "text": item.get("text") or ""}, ensure_ascii=False)
    note = {"type": NOTIFICATION_TYPE, "from": sender, "kind": item.get("kind")}
    note.update({k: item[k] for k in ("chars", "starts", "file") if item.get(k)})
    return json.dumps(note, ensure_ascii=False)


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
        if role == "user" and room.taken_ahead:
            ahead, room.taken_ahead = room.taken_ahead, []  # only the very next caller utterance can be the late one
            if _words_key(text) == ahead[0]:
                return
        if role == "user" and room.exchange and room.exchange[-1].role == "assistant":
            room.unrecorded.extend(room.exchange)  # the voice answered: that exchange is closed
            room.exchange = []
        uid = utterance_id or f"{len(room.unrecorded) + len(room.exchange)}"
        room.exchange.append(Utterance(role, text, uid, call_id))
        await self.flush(room_id)

    def take_request(self, room_id: str, current: str = "") -> str:
        """The caller's words of the current exchange, taken as a delegated turn's user message (not recorded again).
        ``current``: the delegation's own copy of the caller's words, when the voice's delegation carries them (GPT-Live
        V3: the delegation item's ``input_text`` is the caller's turn). It can arrive before that utterance's
        transcript; then it ends the message, and the late transcript is not taken or recorded again."""
        room = self._room(room_id)
        words = [u.text for u in room.exchange if u.role == "user"]
        room.exchange = [u for u in room.exchange if u.role != "user"]
        key = _words_key(current)
        if key and (not words or _words_key(words[-1]) != key):
            words.append(current.strip())
            room.taken_ahead = [key]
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
                # Through the gateway, which keeps this process's cached agent valid for its own observed rows.
                await runner.append_observed_message(entry.session_key, entry.session_id,
                                                     f"rtc:{u.call_id}:{u.utterance_id}", u.role, u.text,
                                                     {"origin": u.origin, "call_id": u.call_id})
            except Exception as exc:  # most often a turn holds the lease: retried at the next flush
                logger.debug("Matrix RTC: call utterance deferred (%s)", exc)
                return
            room.unrecorded.pop(0)

    # ── held texts ──────────────────────────────────────────────────────────────────────────────────
    def hold(self, room_id: str, event: Any, inline_chars: int = INLINE_CHARS) -> dict[str, Any]:
        item = text_item(event, inline_chars)
        room = self._room(room_id)
        room.held.append(Held(event, whole=item["kind"] == "text"))
        del room.held[:-MAX_HELD]
        return item

    async def open_for_kip(self, room_id: str, call_id: str, group: bool = False) -> list[Any]:
        """The voice handed over to Kip (``dig_in``): the messages it only had notifications for are opened for him,
        in full, on this turn, and so are whole texts still unread (a voice that cannot be woken by a text had it only
        as context). A text becomes a row of the call (the sender's words, ``origin: text``) before the turn; media
        rides on the turn's own event (the caller returns their events). All of them are read now."""
        opened = [h for h in self._room(room_id).held if not h.read]
        for h in opened:
            h.read = True
            event = h.event
            if not getattr(event, "media_urls", None):
                text = str(event.text or "")
                if group:
                    text = f"[{event.user_name or event.user_id}] {text}"
                self._room(room_id).unrecorded.append(
                    Utterance("user", text, f"text:{event.message_id}", call_id, TEXT_ORIGIN))
        if opened:
            await self.flush(room_id)
        return [h.event for h in opened]

    async def given_to_voice(self, room_id: str, event_id: str, call_id: str, content: str) -> Optional[Any]:
        """The voice has the held text ``event_id``: it is read, and Kip's session gets it as a row of the call (the
        sender's words as a user message, ``origin: text``) for his next turn. The event, or None if not held."""
        found = self.read(room_id, [event_id])
        if not found:
            return None
        self._room(room_id).unrecorded.append(Utterance("user", content, f"text:{event_id}", call_id, TEXT_ORIGIN))
        await self.flush(room_id)
        return found[0].event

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
