"""What a background memory/skill review reads: the full snapshot, or a bounded window of it.

An ordinary Hermes conversation is bounded by Hermes' own compaction, so the review replays the parent's full
snapshot (warm cache reads on the same model). A conversation served by a native runtime (Claude Code, Codex) is not:
the runtime owns and compacts its working context, while Hermes' transcript mirror only grows (thousands of rows,
millions of tokens). Replaying that mirror sent the whole history to the review model, which failed "prompt is too
long" and then summarized its own copy with a full compression call.

There the review reads a window instead: the messages since its last completed review (an in-memory watermark,
verified by fingerprint), else the last ``turns`` user turns, newest first under a hard token budget, tool results
and arguments clipped. The runtime's handoff summary (the context a fresh native session was seeded with, or a Hermes
compaction summary before the window) leads it, clipped, for orientation. A window that cannot fit is skipped; the
review fork never compresses a window. An ordinary conversation whose snapshot outgrew its own context window gets
the same window rather than an overflow and a summary call.
"""
from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

WINDOW_TOKENS_DEFAULT = 60_000
TURNS_DEFAULT = 10
_TOOL_RESULT_CHARS = 2_000
_ARGUMENT_CHARS = 2_000
_MESSAGE_CHARS = 16_000
_LEAD_SHARE = 0.2  # of the window budget, for the handoff summary
_KEEP_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


@dataclass
class ReviewInput:
    """What the review fork replays. ``windowed``: a bounded window (the fork must not compress it). ``skip``: the
    reason no review runs (no model call). ``mark``: the watermark a completed review of this input installs."""
    history: list[dict] = field(default_factory=list)
    windowed: bool = False
    skip: Optional[str] = None
    mark: Optional[dict] = None
    tokens: int = 0
    first: int = 0
    since: str = ""


def native_route(agent: Any) -> bool:
    """The parent conversation is served by an external (native) runtime."""
    try:
        from agent.agent_runtime import is_external_api_mode
        return is_external_api_mode(getattr(agent, "api_mode", None))
    except Exception:
        return False


def window_token_budget(task_cfg: Optional[dict]) -> int:
    """``auxiliary.background_review.window_tokens`` (a positive int), else the default."""
    try:
        value = int((task_cfg or {})["window_tokens"])
    except (KeyError, TypeError, ValueError):
        return WINDOW_TOKENS_DEFAULT
    return value if value > 0 else WINDOW_TOKENS_DEFAULT


def _estimate(messages: list[dict]) -> int:
    from agent.model_metadata import estimate_messages_tokens_rough
    return estimate_messages_tokens_rough(messages)


def review_mark(snapshot: list[dict]) -> Optional[dict]:
    """The watermark for ``snapshot``: its length and the fingerprint of its last message."""
    from agent.usage_anchor import message_fingerprint
    if not snapshot:
        return None
    return {"count": len(snapshot), "fp": message_fingerprint(snapshot[-1])}


def _mark_start(snapshot: list[dict], mark: Any) -> Optional[int]:
    """Index after the last reviewed message, when ``mark`` still names a message of ``snapshot`` (a rewritten or
    shortened transcript fails closed: None)."""
    from agent.usage_anchor import message_fingerprint
    if not isinstance(mark, dict):
        return None
    count = mark.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or not 0 < count <= len(snapshot):
        return None
    return count if mark.get("fp") and message_fingerprint(snapshot[count - 1]) == mark["fp"] else None


def _turns_start(snapshot: list[dict], turns: int) -> int:
    """Index of the first message of the last ``turns`` user turns."""
    seen = 0
    for index in range(len(snapshot) - 1, -1, -1):
        if isinstance(snapshot[index], dict) and snapshot[index].get("role") == "user":
            seen += 1
            if seen >= turns:
                return index
    return 0


def _text(content: Any) -> str:
    from agent.runtime_context import content_text
    return content_text(content)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]} …[clipped {len(text) - limit:,} chars]"


def _clip_message(message: Any) -> Optional[dict]:
    """A provider-visible copy (role/content/tool calls only; reasoning and metadata dropped), clipped."""
    if not isinstance(message, dict) or message.get("role") not in ("user", "assistant", "tool"):
        return None
    out = {k: copy.deepcopy(message[k]) for k in _KEEP_KEYS if message.get(k) is not None}
    role = out["role"]
    out["content"] = _clip(_text(message.get("content")),
                           _TOOL_RESULT_CHARS if role == "tool" else _MESSAGE_CHARS)
    calls = [c for c in out.get("tool_calls") or [] if isinstance(c, dict)]
    for call in calls:
        function = call.get("function")
        if isinstance(function, dict) and len(str(function.get("arguments") or "")) > _ARGUMENT_CHARS:
            function["arguments"] = json.dumps({"clipped_arguments": str(function["arguments"])[:_ARGUMENT_CHARS]})
    if calls:
        out["tool_calls"] = calls
    else:
        out.pop("tool_calls", None)
    if role == "assistant" and not out["content"] and not calls:
        return None  # reasoning-only
    return out


def _handoff_summary(agent: Any, snapshot: list[dict], start: int) -> str:
    """The newest summary standing for the history before the window: a Hermes compaction summary row before it, else
    the summary a native session's binding records it was seeded with (``<runtime>_imported_context``)."""
    for message in reversed(snapshot[:start]):
        if isinstance(message, dict) and message.get("_compressed_summary"):
            return _text(message.get("content")).strip()
    from agent.runtime_host_helpers import agent_store
    db, session_id = agent_store(agent), getattr(agent, "session_id", None)
    if db is None or not session_id:
        return ""
    try:
        sessions = getattr(db, "sessions", None)  # a storage interface handle; a worker's own store answers get_session
        if sessions is not None:
            record = sessions.get(session_id)
            raw = record.model_config if record is not None else None
        else:
            raw = (db.get_session(session_id) or {}).get("model_config")
        config = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except Exception:
        logger.debug("background review: binding read failed", exc_info=True)
        return ""
    for key, record in config.items():
        if not (str(key).endswith("_imported_context") and isinstance(record, dict)
                and record.get("owner") == session_id and isinstance(record.get("messages"), list)):
            continue
        summary = [_text(m.get("content")).strip() for m in record["messages"]
                   if isinstance(m, dict) and m.get("_kind") == "summary"]
        if any(summary):
            return "\n\n".join(s for s in summary if s)
    return ""


def _window(agent: Any, snapshot: list[dict], budget: int, turns: int, why: str) -> ReviewInput:
    from agent.runtime_context import tool_groups
    mark = review_mark(snapshot)
    start = _mark_start(snapshot, getattr(agent, "_background_review_watermark", None))
    since = "since the last review" if start is not None else f"the last {turns} user turn(s)"
    if start is None:
        start = _turns_start(snapshot, turns)
    groups = [g for g in tool_groups([m for m in map(_clip_message, snapshot[start:]) if m])
              if g[0].get("role") != "tool"]  # a result whose call is before the window
    if not any(m.get("role") == "user" and m.get("content") for g in groups for m in g):
        return ReviewInput(skip=f"nothing new {since}", mark=mark, since=since)
    lead = _handoff_summary(agent, snapshot, start)
    lead = _clip(lead, int(budget * _LEAD_SHARE) * 4) if lead else ""
    header = (f"[Background review input ({why}): the newest messages of this conversation, {since}. Earlier "
              "history is not included"
              + (". Earlier context, summarized, for orientation only (it was available to earlier reviews):\n\n"
                 + lead + "\n\n[End of earlier context.]" if lead else ".") + "]")
    used = _estimate([{"role": "user", "content": header}])
    kept: list[list[dict]] = []
    for group in reversed(groups):
        cost = _estimate(group)
        if used + cost > budget:
            break
        kept.append(group)
        used += cost
    history = [m for g in reversed(kept) for m in g]
    if not any(m.get("role") == "user" and m.get("content") for m in history):
        return ReviewInput(skip=f"the newest turn does not fit the {budget:,}-token review window", mark=mark,
                           since=since)
    if history[0].get("role") == "user":
        history[0] = {**history[0], "content": f"{header}\n\n{history[0]['content']}"}
    else:
        history.insert(0, {"role": "user", "content": header})
    return ReviewInput(history, True, None, mark, used, len(snapshot) - sum(len(g) for g in kept), since)


def build_review_input(agent: Any, snapshot: list[dict], task_cfg: Optional[dict],
                       full_replay_ceiling: Optional[int]) -> ReviewInput:
    """The review's input for ``snapshot``: the full snapshot for an ordinary conversation within
    ``full_replay_ceiling`` tokens (the parent's context window; None: no ceiling), else a bounded window (or a
    skip)."""
    snapshot = list(snapshot or [])
    native = native_route(agent)
    if not native:
        tokens = _estimate(snapshot)
        if not full_replay_ceiling or tokens <= full_replay_ceiling:
            return ReviewInput(snapshot, mark=review_mark(snapshot), tokens=tokens)
    turns = getattr(agent, "_memory_nudge_interval", 0)
    turns = turns if isinstance(turns, int) and not isinstance(turns, bool) and turns > 0 else TURNS_DEFAULT
    why = "native runtime conversation" if native else "conversation over the full-replay ceiling"
    return _window(agent, snapshot, window_token_budget(task_cfg), turns, why)
