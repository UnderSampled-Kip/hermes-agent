"""Render Hermes' prior transcript as a one-shot seed for a FRESH native session (a codex app-server thread or a
native runtime session), plus the binding-staleness and omitted-history records both native runtimes share.

A codex thread is the model-side continuity store, so a thread that codex hands back via
``thread/resume`` already knows the conversation. A thread started from scratch does not: a session
that ran on another provider before ``/model`` switched to openai-codex, a session whose stored thread
codex could not resume, or a thread retired mid-session (prompt composition change, wedged client)
would otherwise start blind (#26035, #74712; direction from #26081 by @LeonSGP43).

The seed rides on ``thread/start.developerInstructions`` after the prompt composition: codex inserts
that as the first developer message of every request in the thread, so the cap below bounds a
per-request cost and keeps the most recent turns (the ones the next answer depends on).

The tail is a PARTIAL view. ``build_history_seed`` says so in the seed, names the canonical Hermes session id
and the stored-message boundary, and returns that boundary so ``session_search`` can serve the omitted rows
of this session (they are not in this runtime's context, unlike Hermes' own live history).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
from persistence.conversation.messages import ConversationRequest, TranscriptRead

logger = logging.getLogger(__name__)

# Tail cap on the rendered history; ~8k tokens, resent by codex on every request of the thread.
MAX_HISTORY_SEED_CHARS = 32_000
_TOOL_RESULT_PREVIEW_CHARS = 400

_HEADER = ("Prior conversation from this Hermes session (the thread you are continuing was started fresh; "
           "treat these turns as already having happened):")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p if isinstance(p, str) else p.get("text", "") for p in content if isinstance(p, (str, dict))]
        return "\n".join(p for p in parts if p)
    return ""


def _render_row(msg: dict[str, Any]) -> str:
    role = msg.get("role")
    text = _text_of(msg.get("content")).strip()
    if role == "user":
        return f"[USER]\n{text}" if text else ""
    if role == "assistant":
        calls = [c.get("function", {}).get("name") for c in msg.get("tool_calls") or [] if isinstance(c, dict)]
        lines = [f"[ASSISTANT]\n{text}"] if text else []
        if calls:
            lines.append("[ASSISTANT called tools: " + ", ".join(c for c in calls if c) + "]")
        return "\n".join(lines)
    if role == "tool":
        if len(text) > _TOOL_RESULT_PREVIEW_CHARS:
            text = text[:_TOOL_RESULT_PREVIEW_CHARS] + " …"
        return f"[TOOL RESULT]\n{text}" if text else ""
    return ""  # system rows are the prompt composition, already sent as developerInstructions


def transcript_head(db: Any, session_id: str | None) -> int | None:
    """Newest active row id of the session transcript: the cursor a native binding is stamped with once the
    turn's rows are durable. None when the store cannot report it (worker stores), which reads as a legacy binding."""
    return (db.messages.conversation_revision(session_id).max_active_id or None) if session_id else None


def _rows_after(db: Any, session_id: str, after_id: int | None = None) -> list[dict[str, Any]]:
    """The active transcript rows of ``session_id`` as stored row dicts, after ``after_id`` when given."""
    request = TranscriptRead(after_id=after_id) if after_id is not None else TranscriptRead()
    return [row.as_wire_row() for row in db.messages.read_transcript(session_id, request)]


def _observed_outside_turn(row: dict[str, Any]) -> bool:
    """A message recorded outside any turn (``SessionDB.append_observed_message``, e.g. what was said on a call).
    No runtime's session took part in it, so it cannot make a native binding stale: the native session never had it
    to lose. It stays in Hermes' transcript (recall, a fresh session's seed)."""
    metadata = row.get("display_metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return False
    return isinstance(metadata, dict) and bool(metadata.get("observation_id"))


def observed_after(db: Any, session_id: str, checkpoint: Any) -> list[dict[str, Any]]:
    """The messages recorded outside any turn (``append_observed_message``) after ``checkpoint``, oldest first:
    ``{"role": "user" | "assistant", "text", "id"}``. A native runtime hands these to its bound session before its next
    turn, through its own native channels; nothing here frames them. Empty without a checkpoint (no bound session to
    catch up)."""
    if not isinstance(checkpoint, int) or isinstance(checkpoint, bool):
        return []
    out = []
    for row in db.get_messages(session_id, after_id=checkpoint):
        if row.get("role") in {"user", "assistant"} and _observed_outside_turn(row) and str(row.get("content") or "").strip():
            out.append({"role": row["role"], "text": str(row["content"]), "id": row.get("id")})
    return out


def binding_is_stale(db: Any, session_id: str, checkpoint: Any, refused_through: Any = None) -> bool:
    """True when Hermes' transcript moved on without the native session holding ``checkpoint``.

    The native session has seen every row up to ``checkpoint``. Stale: that row was rewound or compacted away, or
    any conversation row other than the turn being submitted (the trailing user row) follows it -- another runtime's
    turn, a failed or interrupted turn, a Hermes compaction summary. A binding without a checkpoint predates this
    check and cannot be proven stale, so it keeps resuming; the next completed turn stamps it.

    ``refused_through`` is the newest row of a turn the native session was BUSY for: refused before delivery, so the
    thread neither saw nor changed anything and those rows do not make it stale. It is recorded only after the
    binding was found fresh, so it never covers another runtime's turn."""
    if not isinstance(checkpoint, int) or isinstance(checkpoint, bool):
        return False
    if db.messages.message_role(session_id, checkpoint) is None:
        return True
    after, refused = checkpoint, isinstance(refused_through, int) and not isinstance(refused_through, bool)
    if refused:
        after = max(checkpoint, refused_through)
    tail = [row for row in _rows_after(db, session_id, after)
            if row.get("role") in {"user", "assistant", "tool"} and not _observed_outside_turn(row)]
    if refused and tail and tail[0].get("display_kind") == FAILED_TURN_DISPLAY_KIND:
        tail = tail[1:]  # the boundary row that closed the refused turn itself
    return bool(tail[:-1] if tail and tail[-1].get("role") == "user" else tail)


def _prior_rendered(messages: list[dict[str, Any]] | None) -> list[str]:
    """Rendered prior turns, oldest first. The trailing user row is the turn being submitted: never included."""
    rows = list(messages or [])
    if rows and rows[-1].get("role") == "user":
        rows = rows[:-1]
    return [r for r in (_render_row(m) for m in rows if isinstance(m, dict)) if r]


def _fit_tail(rendered: list[str]) -> tuple[str, int]:
    """The seed body and the index of the first rendered row it carries whole (a row the cap cuts through is
    not whole: only its tail is delivered)."""
    body = "\n\n".join(rendered)
    if len(body) <= MAX_HISTORY_SEED_CHARS:
        return body, 0
    cut, start = len(body) - MAX_HISTORY_SEED_CHARS, 0
    for index, row in enumerate(rendered):
        if start >= cut:
            return "[… earlier turns omitted …]\n\n" + body[cut:], index
        start += len(row) + 2
    return "[… earlier turns omitted …]\n\n" + body[cut:], len(rendered)


def render_history_seed(messages: list[dict[str, Any]] | None) -> str:
    """Prior turns as one text block, newest last; empty when there is nothing before the current
    user message."""
    rendered = _prior_rendered(messages)
    return f"{_HEADER}\n\n{_fit_tail(rendered)[0]}" if rendered else ""


@dataclass(frozen=True)
class HistorySeed:
    """The seed text and, when part of the session was left out, the stored-message id below which this
    session's rows were NOT delivered (None: nothing omitted, or the boundary could not be proven)."""
    text: str = ""
    omitted_before: int | None = None


def _omitted_boundary(db: Any, session_id: str, delivered: list[str]) -> tuple[int, int] | None:
    """``(first delivered message id, omitted message count)`` for the canonical session, or None.

    The delivered rows are proven to be the newest stored rows of ``session_id`` by comparing their rendering
    with the stored transcript; a transcript that disagrees (unsaved rows, an ancestor lineage in memory)
    yields no boundary rather than a guessed one."""
    try:
        stored = [m.as_openai_message() for m in db.messages.read_conversation(
            session_id, ConversationRequest(include_row_ids=True))]
    except Exception:
        logger.debug("history seed: cannot read %s to bound the omission", session_id, exc_info=True)
        return None
    if stored and stored[-1].get("role") == "user":
        stored = stored[:-1]
    pairs = [(row.get("_row_id"), _render_row(row)) for row in stored]
    pairs = [(row_id, text) for row_id, text in pairs if text]
    kept = len(delivered)
    if kept >= len(pairs) or [text for _, text in pairs[len(pairs) - kept:]] != delivered:
        return None
    first = pairs[len(pairs) - kept][0] if kept else (pairs[-1][0] or 0) + 1
    return (first, len(pairs) - kept) if isinstance(first, int) else None


def _partial_notice(session_id: str | None, tool: str | None, omitted: int | None, boundary: int | None) -> str:
    lead = ("PARTIAL HISTORY: only the most recent turns below were carried over"
            + (f"; {omitted} earlier message(s) of this conversation were left out" if omitted else "; earlier turns were left out")
            + f", and tool results are cut to {_TOOL_RESULT_PREVIEW_CHARS} characters.")
    if not tool or not session_id:
        return lead + " Hermes recall is not available in this session, so the omitted turns cannot be retrieved here; say so rather than guessing."
    ident = (f" The canonical Hermes session id is {session_id} (Hermes' own id, not your native runtime session id).")
    if boundary is None:
        return (lead + ident + f" The omitted turns could not be mapped to stored message ids, so {tool} with session_id='{session_id}' "
                "shows only the first 20 and last 10 stored messages of the session.")
    return (lead + ident + f" The omitted messages are stored there with message ids below {boundary}. To recover a fact from them, call {tool} "
            f"with query='<keywords>' (matches in the omitted range are returned for this session), then {tool} with "
            f"session_id='{session_id}' and around_message_id=<the hit's message id> to read the messages around it. "
            "Do not guess at omitted details when you can look them up.")


def build_history_seed(messages: list[dict[str, Any]] | None, agent: Any, names: dict[str, str]) -> HistorySeed:
    """``render_history_seed`` plus, when the cap omitted turns, a notice saying the history is partial, which
    Hermes session holds the rest and which tool retrieves it. ``names`` is the runtime's wire-name -> Hermes
    tool map: recall is offered only when the host selected ``session_search`` for this agent, and only a proven
    boundary makes ``session_search`` serve the omitted rows."""
    rendered = _prior_rendered(messages)
    if not rendered:
        return HistorySeed()
    body, first = _fit_tail(rendered)
    if first == 0:
        return HistorySeed(f"{_HEADER}\n\n{body}")
    session_id = getattr(agent, "session_id", None)
    tool = recall_wire_name(agent, names)
    db = agent._get_session_db_for_recall() if tool and session_id else None
    if db is not None:  # a SessionDB stand-in forwards to the agent's storage interface handle
        from agent.runtime_host_helpers import agent_store
        db = agent_store(agent) or db
    found = _omitted_boundary(db, session_id, rendered[first:]) if db is not None else None
    notice = _partial_notice(session_id, tool, found[1] if found else None, found[0] if found else None)
    return HistorySeed(f"{_HEADER}\n\n{notice}\n\n{body}", found[0] if found else None)


def _is_floor(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def omitted_history_floor(agent: Any) -> int | None:
    """The stored-message id below which the agent's native session was NOT given this session's rows
    (a seeded fresh native session / Codex thread, or one resumed from a binding that recorded the floor);
    None for Hermes' own loop and for native sessions that carry no proven omission."""
    from agent.agent_runtime import runtimes_for_agent
    for runtime in runtimes_for_agent(agent):
        floor = getattr(runtime.session(agent), "omitted_before", None)
        if _is_floor(floor):
            return floor
    return None


def omitted_history_record(native_id: str | None, floor: int | None, owner: str | None,
                           through: int | None = None) -> dict[str, Any] | None:
    """The proven floor stamped with the native session it belongs to and the canonical Hermes session whose row ids
    it counts, for that session row's ``model_config`` next to the binding. ``through`` is the newest Hermes row the
    session holds only through its seed (``seed_through``), so an export of it can carry those rows. None (the key
    is cleared) unless the ids and a floor or boundary exist: a never-seeded or legacy binding carries no record, and
    a zero floor means nothing was omitted."""
    if not (native_id and owner and (_is_floor(floor) or _is_floor(through))):
        return None
    record = {"native_id": native_id, "owner": owner, "before": floor if _is_floor(floor) else None}
    if _is_floor(through):
        record["through"] = through
    return record


def restored_omitted_floor(record: Any, native_id: str | None, owner: str | None) -> int | None:
    """The floor recorded for exactly ``native_id`` under exactly ``owner``. A missing, malformed, other-session or
    copied-from-elsewhere record is no omission: a floor is never guessed for a binding that did not record one."""
    if (native_id and owner and isinstance(record, dict) and record.get("native_id") == native_id
            and record.get("owner") == owner and _is_floor(record.get("before"))):
        return record["before"]
    return None


def restored_seed_through(record: Any, native_id: str | None, owner: str | None) -> int | None:
    """The seed boundary recorded for exactly ``native_id`` under exactly ``owner`` (None: none recorded)."""
    if (native_id and owner and isinstance(record, dict) and record.get("native_id") == native_id
            and record.get("owner") == owner and _is_floor(record.get("through"))):
        return record["through"]
    return None


def seed_through(db: Any, session_id: str | None) -> int | None:
    """Newest active conversation row of ``session_id`` before the turn being submitted (a trailing user row): the
    last row a seed built now can carry, and so the boundary below which a fresh native session holds this
    conversation only through its seed. None when the store cannot say."""
    try:
        rows = [r for r in _rows_after(db, session_id) if r.get("role") in {"user", "assistant", "tool"}]
    except Exception:
        logger.debug("history seed: cannot read %s for its seed boundary", session_id, exc_info=True)
        return None
    if rows and rows[-1].get("role") == "user" and not rows[-1].get("_compressed_summary"):
        rows = rows[:-1]
    return rows[-1].get("id") if rows and _is_floor(rows[-1].get("id")) else None


def recall_wire_name(agent: Any, names: dict[str, str]) -> str | None:
    """Wire name of ``session_search`` when the host selected it for this agent (the bridge tool surface)."""
    if "session_search" not in (getattr(agent, "valid_tool_names", None) or ()):
        return None
    return next((wire for wire, name in names.items() if name == "session_search"), None)
