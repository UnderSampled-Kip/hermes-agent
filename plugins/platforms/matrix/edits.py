"""Matrix message edits (``m.replace``) as model input (personal overlay).

An edit by a message's own author becomes one new inbound text through the ordinary path: its text is a diff of
the previous version against the new one, and the edited message is named by ``MessageEvent.metadata``
(``edits_message_id``, plus ``previous_edit_id`` for an edit of an edit), which the gateway renders into the
"Gateway message origin" block. Dropped without a message: edits by anyone but the author (invalid per the
spec; that also covers edits of the bot's own messages), the bot's own edits, media/caption edits, and edits
that leave the text unchanged apart from whitespace.
"""
import asyncio
import difflib
import logging
import re
from collections import OrderedDict
from typing import Any, NamedTuple, Optional

from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.matrix.reply_context import FETCH_TIMEOUT_SECONDS

logger = logging.getLogger("plugins.platforms.matrix.adapter")

_CACHE_SIZE = 512
_CONTEXT_WORDS = 6  # unchanged words kept on each side of a change; longer unchanged runs collapse to "…"
_MIN_WORD_DIFF_SIMILARITY = 0.5  # below this the versions are shown whole (a rewrite reads badly interleaved)
# Named without brackets: the origin block escapes them in its JSON.
WORD_DIFF_FORMAT = "git --word-diff=plain (removed and added words marked; an ellipsis is unchanged text left out)"
LINE_DIFF_FORMAT = "whole versions ('- ' lines: previous, '+ ' lines: new)"


class EditBase(NamedTuple):
    """The current version of an edited (or editable) message."""
    author_id: Optional[str]
    text: str
    version_id: str  # the event that carries this version: the message itself, or its latest edit
    thread_id: Optional[str]


def edit_plain_text(content: dict) -> str:
    """The comparable text of a message content: its body without the transport reply quote."""
    from plugins.platforms.matrix.adapter import _strip_reply_fallback
    body = content.get("body")
    if not isinstance(body, str):
        return ""
    if (content.get("m.relates_to") or {}).get("m.in_reply_to"):
        body = _strip_reply_fallback(body)
    return body.strip()


def _same_text(a: str, b: str) -> bool:
    return a.split() == b.split()


def _tokens(text: str) -> list[tuple[str, str]]:
    """(word, whitespace after it) pairs; the text is the concatenation of them."""
    return [(m.group(1), m.group(2)) for m in re.finditer(r"(\S+)(\s*)", text)]


def _join(tokens: list[tuple[str, str]]) -> str:
    return "".join(w + s for w, s in tokens[:-1]) + (tokens[-1][0] if tokens else "")


def render_edit_diff(old: str, new: str) -> tuple[str, str]:
    """(diff text, format) for an edit. Word-level with collapsed context when the versions are mostly alike;
    otherwise the previous and new versions whole, line-prefixed."""
    a, b = _tokens(old), _tokens(new)
    matcher = difflib.SequenceMatcher(None, [w for w, _ in a], [w for w, _ in b], autojunk=False)
    if matcher.ratio() < _MIN_WORD_DIFF_SIMILARITY:
        lines = [f"- {line}" for line in old.splitlines()] + [f"+ {line}" for line in new.splitlines()]
        return "\n".join(lines), LINE_DIFF_FORMAT
    out: list[str] = []
    opcodes = matcher.get_opcodes()
    for index, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            run = b[j1:j2]
            ws = run[-1][1] or a[i2 - 1][1]  # before a trailing deletion the new text ends without a space
            head = 0 if index == 0 else _CONTEXT_WORDS  # words kept after the previous change
            tail = 0 if index == len(opcodes) - 1 else _CONTEXT_WORDS  # words kept before the next one
            if len(run) > head + tail + 1:
                kept = ([_join(run[:head])] if head else []) + ["…"] + ([_join(run[-tail:])] if tail else [])
                out.append(" ".join(kept) + (ws if tail else ""))
            else:
                out.append(_join(run) + ws)
            continue
        gap = (b[j2 - 1][1] if j2 > j1 else a[i2 - 1][1]) or ("" if index == len(opcodes) - 1 else " ")
        if i2 > i1:
            out.append(f"[-{_join(a[i1:i2])}-]")
        if j2 > j1:
            out.append(f"{{+{_join(b[j1:j2])}+}}")
        out.append(gap)
    return "".join(out).strip(), WORD_DIFF_FORMAT


class _Lru(OrderedDict):
    def put(self, key: Any, value: Any) -> None:
        self[key] = value
        self.move_to_end(key)
        while len(self) > _CACHE_SIZE:
            self.popitem(last=False)


class MatrixEditMixin:
    @property
    def _edit_bases(self) -> _Lru:
        state = self.__dict__.get("_edit_base_state")
        if state is None:
            state = self.__dict__["_edit_base_state"] = _Lru()
        return state

    def _note_edit_base(self, room_id: str, event_id: str, author_id: str, content: dict,
                        thread_id: Optional[str]) -> None:
        """Remember a delivered text, the base its first edit diffs against."""
        text = edit_plain_text(content)
        if event_id and text:
            self._edit_bases.put((room_id, event_id), EditBase(author_id, text, event_id, thread_id or None))

    async def _fetched_edit_base(self, room_id: str, target_id: str) -> Optional[EditBase]:
        """A message this process never delivered (sent before a restart, or never admitted): its server copy."""
        from mautrix.errors import DecryptionError, MatrixError
        try:
            fetched = await asyncio.wait_for(self._fetch_event_context(room_id, target_id), FETCH_TIMEOUT_SECONDS)
        except (TimeoutError, MatrixError, DecryptionError, OSError) as exc:
            logger.debug("Matrix: edit target %s unavailable: %s", target_id, exc)
            return None
        if fetched is None:
            return None
        return EditBase(fetched.author_id, fetched.text.strip(), target_id, fetched.thread_id)

    async def _handle_edit(self, room_id: str, sender: str, event_id: str, content: dict, relates_to: dict) -> None:
        target_id = relates_to.get("event_id")
        new_content = content.get("m.new_content")
        if not isinstance(target_id, str) or not target_id or not isinstance(new_content, dict):
            return
        msgtype = new_content.get("msgtype")
        if msgtype not in ("m.text", "m.notice") or (msgtype == "m.notice" and not self._process_notices):
            return  # media/caption edits stay ignored, as before
        new_text = edit_plain_text(new_content)
        base = self._edit_bases.get((room_id, target_id))
        delivered = base is not None
        if base is None:
            base = await self._fetched_edit_base(room_id, target_id)
        if base is None or base.author_id != sender:
            logger.debug("Matrix: ignoring edit %s of %s (unknown target or not its author)", event_id, target_id)
            return
        if not new_text or _same_text(new_text, base.text):
            if new_text:
                self._edit_bases.put((room_id, target_id), base._replace(text=new_text, version_id=event_id))
            logger.debug("Matrix: edit %s leaves the text of %s unchanged", event_id, target_id)
            return
        self._edit_bases.put((room_id, target_id), base._replace(text=new_text, version_id=event_id))
        if self._rtc is not None and self._rtc.holding(room_id):
            return  # a live call holds texts; the next edit still diffs against this version
        thread_relation = {"rel_type": "m.thread", "event_id": base.thread_id} if base.thread_id else {}
        # Gated as the edited message (its id, thread and, once delivered, its mention): an edit never opens a
        # new synthetic thread, and an edit of a delivered message needs no fresh @mention.
        ctx = await self._resolve_message_context(
            room_id, sender, target_id, new_text, new_content, thread_relation, mention_claimed=delivered,
            defer_receipt=True)
        if ctx is None:
            return
        _body, _is_dm, _chat_type, thread_id, display_name, source = ctx
        self._background_read_receipt(room_id, event_id)
        self._note_message(room_id, target_id, thread_id, new_text, sender, display_name)
        diff, diff_format = render_edit_diff(base.text, new_text)
        metadata = {"edits_message_id": target_id, "edit_diff_format": diff_format}
        if base.version_id != target_id:
            metadata["previous_edit_id"] = base.version_id
        allow_silent = bool((getattr(self.config, "extra", None) or {}).get("allow_silent_replies", False))
        edit = MessageEvent(
            text=diff, message_type=MessageType.TEXT, source=source, raw_message=content, message_id=event_id,
            user_id=sender, user_name=display_name, reply_expected=False if allow_silent else None,
            reply_anchor_override=target_id, allow_gateway_control=False, metadata=metadata)
        if edit.reply_expected is not False:
            self._rtc_revoke_released(edit)
        await self.handle_message(edit)
