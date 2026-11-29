"""Host helpers shared by the native whole-turn runtimes (Codex app-server, and runtime plugins through ``NativeHost``)."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any, Callable

logger = logging.getLogger(__name__)


def agent_store(agent: Any) -> Any:
    """The storage interface handle the agent writes its session through: its ``persistence`` handle (which is also
    the handle a ``hermes_state.SessionDB`` stand-in forwards to), else its own ``_session_db`` handle, else None."""
    from agent.agent_init_session import agent_interface
    return agent_interface(agent) or getattr(agent, "_session_db", None)


def _call_guarded(fn: Callable | None, fail_msg: str, *fail_args: Any, args: tuple = (), kwargs: dict | None = None):
    """Invoke an optional display/debug callback; a buggy hook must never tear down the turn."""
    if fn is None:
        return
    try:
        fn(*args, **(kwargs or {}))
    except Exception:
        logger.debug(fail_msg, *fail_args, exc_info=True)


def _consume_user_interrupt(agent, active: bool = True) -> tuple[bool, Any]:
    """(user_interrupted, interrupt_message); clears the agent-level interrupt so a hard
    stop cannot poison the next turn (mirrors the conversation-loop finalizer)."""
    interrupted = bool(active and getattr(agent, "_interrupt_requested", False))
    message = getattr(agent, "_interrupt_message", None) if interrupted else None
    if interrupted:
        agent.clear_interrupt()
    return interrupted, message


def _native_developer_instructions(agent) -> str:
    """The prompt composition the standard loop sends as its system message (turn_context order)."""
    developer_instructions = getattr(agent, "_cached_system_prompt", None) or ""
    if getattr(agent, "ephemeral_system_prompt", None):
        developer_instructions = (developer_instructions + "\n\n" + agent.ephemeral_system_prompt).strip()
    return developer_instructions


def _redact_projected_assistant_row(message: dict[str, Any]) -> None:
    """Storage-boundary scrub of one projected assistant row, as ``build_assistant_message`` does on the
    chat path (#43666): ``content`` and the unsigned reasoning copies are masked in place (no-op with
    ``security.redact_secrets`` off). Runs after ``_prepare_native_output``, which finds the final row by
    its raw text. Tool-call arguments stay verbatim (#43083)."""
    if message.get("role") != "assistant":
        return
    from agent.reasoning_summaries import redact_reasoning_fields
    from agent.redact_phone_policy import redact_assistant_reply
    content = message.get("content")
    if isinstance(content, str) and content:
        message["content"] = redact_assistant_reply(content)
    redact_reasoning_fields(message)


def _persist_projected_messages(agent, turn, messages: list[dict[str, Any]]) -> bool:
    """Splice the projected messages into ``messages`` and flush them to the session DB; True when the
    rows are durable in the session DB (the codex thread binding may then be published).

    Bypasses conversation_loop's per-step _persist_session(); the flush dedups via _DB_PERSISTED_MARKER so
    only the new codex rows are written. The agent stays the sole persister (agent_persisted=True): a
    gateway re-write would re-INSERT the user turn."""
    if not turn.projected_messages:
        return False
    from agent.message_metadata import append_message
    _prepare_native_output(agent, turn)
    projected_messages = turn.projected_messages
    # Turn-start persistence owns the accepted input. Codex's leading user item
    # only echoes its coerced wire text; later/nonmatching events remain real.
    submitted_user_text = getattr(turn, "submitted_user_text", None)
    first = projected_messages[0]
    if (submitted_user_text is not None and first.get("role") == "user"
            and first.get("content") == submitted_user_text):
        projected_messages = projected_messages[1:]
    for projected_message in projected_messages:
        _redact_projected_assistant_row(projected_message)
        append_message(messages, projected_message)
    if getattr(agent, "_session_db", None) is None:
        return False
    flush_ok = False
    try:
        flush_ok = agent._flush_messages_to_session_db(messages)
    except Exception:
        logger.warning("codex app-server projected-message flush failed", exc_info=True)
    if flush_ok is False:
        # Output already streamed and agent_persisted cannot flip to False: surface the gap loudly.
        logger.warning("codex app-server turn was delivered but could NOT be persisted to the session DB "
                       "(session=%s) — this turn will be missing after restart/resume", getattr(agent, "session_id", None))
    return flush_ok is True


def _coerce_usage_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, float):
        return max(int(value), 0)
    if isinstance(value, str):
        # Only the str->int parse is guarded; a float NaN still raises like it always has.
        with suppress(ValueError):
            return max(int(value), 0)
    return 0


def _queue_token_counts(agent, fail_msg: str, *fail_extra: Any, counts: Callable[[], dict]) -> None:
    """Enqueue per-call accounting for the SessionDB background writer. ``counts`` is built
    lazily inside the guarded try so a stub agent without a session DB is never touched."""
    if not (agent._session_db and agent.session_id):
        return
    try:
        if not agent._session_db_created:
            agent._ensure_db_session()
        from agent.turn_usage import queue_usage  # the storage interface handle's usage queue, else the agent's own store
        queue_usage(agent, **counts())
    except Exception as exc:
        logger.debug(fail_msg, agent.session_id, *fail_extra, exc)


def native_output_text(agent, text):
    """The rewrite already committed by this turn's native persistence, without changing vendor state."""
    record = getattr(agent, "_native_output_transform", None)
    if isinstance(record, tuple) and len(record) == 3 and record[0] == getattr(agent, "_current_turn_id", None):
        return record[2] if text in (record[1], record[2]) else text
    return text


def _prepare_native_output(agent, turn):
    """Native adapters share upstream's rewrite-before-first-flush and held-history contract."""
    from agent.stream_delivery import publish_held_final_row, withhold_held_row
    from agent.turn_finalizer import apply_llm_output_transform
    for row in turn.projected_messages:
        if row.get("role") == "assistant":
            withhold_held_row(agent, row)
    raw = getattr(turn, "final_text", None)
    if not isinstance(raw, str) or not raw:
        return
    turn_id = getattr(agent, "_current_turn_id", "") or ""
    final, transformed, _ = apply_llm_output_transform(agent, raw, turn_id=turn_id)
    agent._native_output_transform = (turn_id, raw, final)
    row = next((row for row in reversed(turn.projected_messages)
                if row.get("role") == "assistant" and row.get("content") == raw), None)
    if row is not None:
        if transformed:
            row.setdefault("api_content", raw)
            row["content"] = final
        publish_held_final_row(agent, row, final, False)
