"""Read one same-room Matrix event through the already-connected client (reply targets, reaction targets)."""
import logging
from typing import Any, NamedTuple, Optional

logger = logging.getLogger("plugins.platforms.matrix.adapter")

FETCH_TIMEOUT_SECONDS = 5.0


class FetchedEvent(NamedTuple):
    """Quotable facts about one fetched ``m.room.message``. ``thread_id`` is the real ``m.thread`` root, or the
    event itself when it is a thread root the bot already tracks, else None (room-level)."""
    text: str
    author_id: Optional[str]
    author_name: Optional[str]
    thread_id: Optional[str]


def _field(event: Any, key: str) -> Any:
    return event.get(key) if isinstance(event, dict) else getattr(event, key, None)


def _valid_target(event: Any, room_id: str, event_id: str) -> bool:
    """Envelope check: same room, same id, not redacted. Plaintext is re-checked after decryption."""
    if str(_field(event, "room_id") or "") != room_id or str(_field(event, "event_id") or "") != event_id:
        return False
    unsigned = _field(event, "unsigned")
    if hasattr(unsigned, "serialize"):
        unsigned = unsigned.serialize()
    return not (isinstance(unsigned, dict) and unsigned.get("redacted_because"))


class MatrixReplyContextMixin:
    async def _fetch_event_context(self, room_id: str, event_id: str) -> Optional[FetchedEvent]:
        """Fetch one same-room target with the connected client's existing crypto.

        mautrix ``get_event()`` deserializes but does not decrypt. Never dispatch the result as inbound,
        follow its own reply/thread relations, or create another client; the caller bounds the whole call.
        The text is third-party message content: callers quote it as data, never as instructions.
        """
        from plugins.platforms.matrix.adapter import RoomID, EventID, _strip_reply_fallback
        client = self._client
        if client is None:
            return None
        target = await client.get_event(RoomID(room_id), EventID(event_id))
        if not _valid_target(target, room_id, event_id):
            return None
        if str(_field(target, "type")) == "m.room.encrypted":
            crypto = getattr(client, "crypto", None)
            if crypto is None:
                return None
            target = await crypto.decrypt_megolm_event(target)
        if not _valid_target(target, room_id, event_id) or str(_field(target, "type")) != "m.room.message":
            return None
        content = _field(target, "content")
        if hasattr(content, "serialize"):
            content = content.serialize()
        if not isinstance(content, dict):
            return None
        text = content.get("body")
        if not isinstance(text, str) or not text.strip():
            return None
        # A target may itself be a reply: strip its transport quote, keep hand-written blockquotes.
        relation = content.get("m.relates_to")
        relation = relation if isinstance(relation, dict) else {}
        if relation.get("m.in_reply_to"):
            text = _strip_reply_fallback(text)
        if not text.strip():
            return None
        thread_id = relation.get("event_id") if relation.get("rel_type") == "m.thread" else None
        if not thread_id and event_id in self._threads:
            thread_id = event_id
        author = _field(target, "sender")
        author_id = str(author) if author else None
        author_name = await self._get_display_name(room_id, author_id) if author_id else None
        return FetchedEvent(text, author_id, author_name, str(thread_id) if thread_id else None)
