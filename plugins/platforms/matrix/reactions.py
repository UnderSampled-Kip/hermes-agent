"""Matrix reactions as model context and as a model-sendable act (personal overlay).

Inbound: a reaction that no approval/picker prompt claims is fanned out to the stock reaction hook and,
behind the ``reaction_triggers`` opt-in (Slack's semantics), becomes a ``reaction:added|removed:<emoji>``
MessageEvent in the session of the reacted-to message, carrying the target as reply context. Outbound:
``add_reaction`` / ``remove_reaction`` are the public adapter verbs ``send_message_tool._handle_react`` calls.
A reaction is conversation data; it never resolves an approval or runs a command.
"""
import asyncio
import logging
from collections import OrderedDict
from typing import Any, NamedTuple, Optional

from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.matrix.reply_context import FETCH_TIMEOUT_SECONDS

logger = logging.getLogger("plugins.platforms.matrix.adapter")

_CACHE_SIZE = 512
_KEY_MAX = 32  # an emoji ZWJ sequence is well under this; a reaction key must not carry prose
_QUOTE_MAX = 2000


class ReactionTarget(NamedTuple):
    thread_id: Optional[str]
    text: str
    author_id: Optional[str]
    author_name: Optional[str]


class _InboundReaction(NamedTuple):
    room_id: str
    target_id: str
    key: str
    sender: str


class _Lru(OrderedDict):
    def put(self, key: Any, value: Any) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > _CACHE_SIZE:
            self.popitem(last=False)


class _ReactionState:
    def __init__(self) -> None:
        self.messages = _Lru()  # (room, event) -> ReactionTarget, from inbound/outbound messages and fetches
        self.inbound = _Lru()  # reaction event id -> _InboundReaction, so a redaction can say what was removed
        self.sent = _Lru()  # (room, target, key) -> our reaction event id, only model-sent reactions


def clean_reaction_key(raw: Any) -> str:
    """Printable, single-token reaction key (reactions come from untrusted senders), bounded."""
    key = "".join(ch for ch in str(raw or "") if ch.isprintable() and not ch.isspace())
    return key[:_KEY_MAX]


def _norm_key(key: str) -> str:
    return key.replace("️", "")


def parse_reaction_triggers(raw: Any) -> Optional[set]:
    """Slack's ``reaction_triggers`` semantics: None = off (default), empty set = every emoji on the bot's own
    messages, non-empty = these emoji on any message."""
    if raw is None or raw is False:
        return None
    if raw is True:
        return set()
    if isinstance(raw, (list, tuple, set)):
        items = raw
    else:
        text = str(raw).strip()
        if not text or text.lower() in {"false", "0", "no", "off"}:
            return None
        if text.lower() in {"true", "1", "yes", "on", "all", "*"}:
            return set()
        items = text.replace(",", " ").split()
    return {_norm_key(clean_reaction_key(i)) for i in items if clean_reaction_key(i)}


class MatrixReactionMixin:
    @property
    def _rx(self) -> _ReactionState:
        state = self.__dict__.get("_reaction_state")
        if state is None:
            state = self.__dict__["_reaction_state"] = _ReactionState()
        return state

    # -- target knowledge -------------------------------------------------------------------------------------

    def _note_message(self, room_id: str, event_id: Optional[str], thread_id: Optional[str], text: str,
                      author_id: Optional[str], author_name: Optional[str] = None) -> None:
        if event_id and text:
            self._rx.messages.put(
                (room_id, str(event_id)),
                ReactionTarget(thread_id or None, text[:_QUOTE_MAX], author_id, author_name))

    async def _reaction_target(self, room_id: str, event_id: str) -> Optional[ReactionTarget]:
        """The message a reaction/act points at: from what this process saw or sent, else one bounded
        same-room fetch. None (never a guess) when it cannot be established."""
        cached = self._rx.messages.get((room_id, event_id))
        if cached is not None:
            return cached
        from mautrix.errors import DecryptionError, MatrixError
        try:
            fetched = await asyncio.wait_for(self._fetch_event_context(room_id, event_id), FETCH_TIMEOUT_SECONDS)
        except (TimeoutError, MatrixError, DecryptionError, OSError) as exc:
            logger.debug("Matrix: reaction target %s unavailable: %s", event_id, exc)
            return None
        if fetched is None:
            return None
        target = ReactionTarget(fetched.thread_id, fetched.text[:_QUOTE_MAX], fetched.author_id, fetched.author_name)
        self._rx.messages.put((room_id, event_id), target)
        return target

    # -- inbound ----------------------------------------------------------------------------------------------

    def _reaction_triggers(self) -> Optional[set]:
        return parse_reaction_triggers((getattr(self.config, "extra", None) or {}).get("reaction_triggers"))

    async def _forward_reaction(self, event: Any, room_id: str, sender: str, event_id: str, target_id: str,
                                key: str) -> None:
        """A reaction no prompt claimed: hook fan-out for every non-self reaction, then opt-in model turn."""
        key = clean_reaction_key(key)
        if not target_id or not key:
            return
        await self._emit_reaction_hook("reaction:added", event, room_id, sender, target_id, key)
        await self._admit_reaction(event, "added", event_id, room_id, sender, target_id, key)

    async def _on_redaction(self, event: Any) -> None:
        """A redaction of a reaction we forwarded is a removal; any other redaction is none of our business, and an
        unknown id never invents an emoji or a target."""
        sender = str(getattr(event, "sender", ""))
        redacts = str(getattr(event, "redacts", "") or "")
        known = self._rx.inbound.get(redacts)
        if not known or self._is_self_sender(sender):
            return
        if sender != known.sender or str(getattr(event, "room_id", "")) != known.room_id:
            return  # someone else's redaction (moderator, other room) is not the reactor taking it back
        self._rx.inbound.pop(redacts, None)
        event_id = str(getattr(event, "event_id", ""))
        if self._is_duplicate_event(event_id):
            return
        await self._emit_reaction_hook("reaction:removed", event, known.room_id, sender, known.target_id, known.key)
        await self._admit_reaction(event, "removed", event_id, known.room_id, sender, known.target_id, known.key,
                                   reaction_event_id=redacts)

    async def _emit_reaction_hook(self, name: str, event: Any, room_id: str, sender: str, target_id: str,
                                  key: str) -> None:
        handler = getattr(self, "_reaction_handler", None)
        if handler is None:
            return
        try:
            await handler({
                "platform": "matrix", "event_name": name, "reaction": key, "user_id": sender,
                "item_user_id": None, "item_type": "message", "channel_id": room_id, "message_ts": target_id,
                "event_ts": getattr(event, "timestamp", None), "raw_event": event})
        except Exception:  # hook contract is non-blocking
            logger.debug("Matrix: reaction hook forwarding failed", exc_info=True)

    async def _reaction_sender_admitted(self, room_id: str, sender: str) -> bool:
        """Same sender/room gates as a room message; an unauthorized reactor is dropped silently (no pairing prompt)."""
        if self._is_system_or_bridge_sender(sender) or any(
                p.search(sender or "") for p in self._ignored_user_patterns):
            return False
        return await self._is_allowed_matrix_room_event(room_id) and self._is_authorized_user(sender, room_id)

    async def _admit_reaction(self, event: Any, action: str, event_id: str, room_id: str, sender: str,
                              target_id: str, key: str, reaction_event_id: Optional[str] = None) -> bool:
        from plugins.platforms.matrix.adapter import _matrix_event_timestamp_seconds, _STARTUP_GRACE_SECONDS
        triggers = self._reaction_triggers()
        if triggers is None or not await self._reaction_sender_admitted(room_id, sender):
            return False
        event_ts = _matrix_event_timestamp_seconds(event)
        if event_ts and event_ts < self._startup_ts - _STARTUP_GRACE_SECONDS:
            return False  # initial-sync replay of an old reaction
        target = await self._reaction_target(room_id, target_id)
        if target is None:
            return False
        if not triggers and not self._is_self_sender(target.author_id or ""):
            return False  # without an allowlist only reactions on our own messages are addressed to us
        if triggers and _norm_key(key) not in triggers:
            return False
        msg = await self._reaction_message_event(
            event_id, room_id, sender, target_id, key, action, target, reaction_event_id=reaction_event_id)
        if self._event_session_key(msg) in self._active_sessions:
            return False  # a reaction never interrupts or steers a running turn
        if action == "added":
            self._rx.inbound.put(event_id, _InboundReaction(room_id, target_id, key, sender))
        await self.handle_message(msg)
        return True

    async def _reaction_message_event(self, event_id: str, room_id: str, sender: str, target_id: str, key: str,
                                      action: str, target: ReactionTarget,
                                      reaction_event_id: Optional[str] = None) -> MessageEvent:
        identity = await self._resolve_room_identity(room_id)
        is_dm = await self._is_dm_room(room_id)
        display_name = await self._get_display_name(room_id, sender)
        source = self.build_source(
            chat_id=room_id, chat_name=identity.display_name, chat_type="dm" if is_dm else "group", user_id=sender,
            user_name=display_name, thread_id=target.thread_id, chat_topic=identity.room_topic,
            guild_id=identity.server_name, parent_chat_id=room_id if target.thread_id else None,
            message_id=target_id)  # the message reacted to is "the triggering message" a reply or reaction targets
        meta = {"action": action, "emoji": key, "target_event_id": target_id,
                "reaction_event_id": reaction_event_id or event_id}
        return MessageEvent(
            text=f"reaction:{action}:{key}", message_type=MessageType.TEXT, source=source, raw_message=meta,
            message_id=event_id, reply_to_message_id=target_id, reply_to_text=target.text,
            reply_to_author_id=target.author_id, reply_to_author_name=target.author_name,
            reply_to_is_own_message=self._is_self_sender(target.author_id or ""), user_id=sender,
            user_name=display_name, reply_expected=False, reply_anchor_override=target_id,
            allow_gateway_control=False, metadata={"matrix_reaction": meta})

    # -- outbound ---------------------------------------------------------------------------------------------

    async def _on_gateway_loop(self, coro):
        """Run on the loop the mautrix client lives on: ``_run_async`` calls the model-tool path from another loop."""
        sync_task = getattr(self, "_sync_task", None)
        loop = sync_task.get_loop() if sync_task is not None else None
        if loop is None or loop is asyncio.get_running_loop():
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))

    async def check_reaction_target(self, chat_id: str, message_id: str, session_thread_id: str = "") -> Optional[str]:
        """None when ``message_id`` is a known message of this room (and of the session's thread, when it has one),
        else the refusal reason. Unknown placement fails closed."""
        return await self._on_gateway_loop(self._check_reaction_target(chat_id, message_id, session_thread_id))

    async def _check_reaction_target(self, room_id: str, message_id: str, session_thread_id: str) -> Optional[str]:
        target = await self._reaction_target(room_id, message_id)
        if target is None:
            return "That message was not found in this room."
        if session_thread_id and message_id != session_thread_id and target.thread_id != session_thread_id:
            return "That message is outside this thread."
        return None

    async def add_reaction(self, chat_id: str, emoji: str, message_id: Optional[str] = None) -> dict[str, Any]:
        return await self._on_gateway_loop(self._add_reaction_verb(chat_id, emoji, message_id))

    async def remove_reaction(self, chat_id: str, message_id: Optional[str] = None,
                              emoji: Optional[str] = None) -> dict[str, Any]:
        return await self._on_gateway_loop(self._remove_reaction_verb(chat_id, message_id, emoji))

    async def _add_reaction_verb(self, room_id: str, emoji: str, message_id: Optional[str]) -> dict[str, Any]:
        key = clean_reaction_key(emoji)
        if not key or key != str(emoji).strip():
            return {"success": False, "error": "emoji must be a single short reaction key"}
        if not message_id:
            return {"success": False, "error": "message_id is required"}
        if await self._reaction_target(room_id, message_id) is None:
            return {"success": False, "error": "That message was not found in this room."}
        if (room_id, message_id, key) in self._rx.sent:
            return {"success": True, "message_id": message_id, "emoji": key, "already_reacted": True}
        reaction_id = await self._send_reaction(room_id, message_id, key)
        if not reaction_id:
            return {"success": False, "error": "Matrix rejected the reaction"}
        self._rx.sent.put((room_id, message_id, key), reaction_id)
        return {"success": True, "message_id": message_id, "emoji": key}

    async def _remove_reaction_verb(self, room_id: str, message_id: Optional[str],
                                    emoji: Optional[str]) -> dict[str, Any]:
        """Retract reactions this process sent for the model (all of them on the message unless ``emoji`` names
        one); the bot's acks and other clients' reactions are not tracked here and are never touched."""
        key = clean_reaction_key(emoji) if emoji else None
        mine = [k for k in list(self._rx.sent) if k[0] == room_id and k[1] == message_id and key in (None, k[2])]
        if not mine:
            return {"success": False, "error": "No reaction of mine on that message to remove."}
        removed = []
        for k in mine:
            if await self.redact_message(room_id, self._rx.sent[k], "reaction removed"):
                self._rx.sent.pop(k, None)
                removed.append(k[2])
        return {"success": bool(removed), "message_id": message_id, "removed": removed}
