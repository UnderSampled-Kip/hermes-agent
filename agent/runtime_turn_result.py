"""The public turn-result contract of an ``AgentRuntime`` and its one normalization point.

``AgentRuntime.run_turn`` returns a ``TurnResult``. Build it with ``turn_result`` (the builder the Codex and Claude
runtimes use) and the host's lifecycle code reads exactly these fields.

Required:
    final_response  str | None   the exact foreground final shown to the user; on failure, the partial text so far
    messages        list[dict]   the canonical transcript for this turn, the host's own list extended in place
    completed       bool         explicit terminal proof the turn finished successfully. It is NEVER inferred from
                                 final_response being present; a failed or interrupted turn keeps its partial text.
Optional (defaulted by ``turn_result``): partial (== not completed), interrupted, interrupt_message, error,
api_calls, plus any runtime-specific extras (thread/turn ids, busy-refusal markers, usage), which pass through untouched.

Persistence ownership is one explicit flag, settled once per turn at dispatch (``finish_runtime_turn``):
    agent_persisted True    the runtime already wrote this turn's rows in ``messages`` to the session DB; nobody else
                            writes them. Codex and Claude say so on every path they return.
    absent / False / not a bool
                            the HOST persists: at dispatch it flushes ``messages`` through the agent's own idempotent
                            per-message flush (rows a runtime already flushed that way are never written twice), then
                            reports ``agent_persisted=True``. If nothing could be written (the agent has no session DB,
                            or the flush failed) it reports False, which is the only case the gateway writes the rows.
Because dispatch always settles the key, the gateway's absent-key defaults (run_turn_runner, run_turn_persistence) never
decide an external runtime's turn; they remain for the ordinary Hermes loop. A runtime that persists through some other
path must return ``agent_persisted=True``.

Compatibility for existing plugin dicts: the host normalizes a result once, at dispatch (``normalize_turn_result``).
A well-formed result is returned as the SAME object, untouched. Missing optional fields are defaulted (``final_response``
None); ``partial`` may stand in for ``completed`` when it is an explicit bool (recorded in ``result_normalized``). A missing
or non-bool ``completed``, or a non-dict result, becomes an explicit failure that carries ``result_contract_violations``
and an error naming the runtime, so it is never silently persisted as a bare failed human turn nor reported as success.
Shape repairs (non-str ``final_response``, non-bool ``agent_persisted``) apply on the failure path too. Vendor detail
beyond the fields above is not validated.
"""
from __future__ import annotations

import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

RESULT_VIOLATIONS_KEY = "result_contract_violations"
RESULT_NORMALIZED_KEY = "result_normalized"


class TurnResult(TypedDict, total=False):
    final_response: str | None
    messages: list[dict[str, Any]]
    completed: bool
    partial: bool
    interrupted: bool
    interrupt_message: Any
    error: Any
    api_calls: int
    agent_persisted: bool
    result_contract_violations: list[str]
    result_normalized: list[str]


def turn_result(interrupt: tuple[bool, Any], messages: list[dict[str, Any]], *, api_calls: int, completed: bool,
                error: Any, final_response: Any, **extra: Any) -> dict[str, Any]:
    """Result shape shared with the chat_completions path (``partial`` == ``not completed``)."""
    user_interrupted, interrupt_message = interrupt
    return {
        "final_response": final_response, "messages": messages, "api_calls": api_calls,
        "completed": completed, "partial": not completed, "interrupted": user_interrupted,
        **({"interrupt_message": interrupt_message} if interrupt_message else {}),
        "error": error, **extra,
    }


def _repair_shape(result: dict[str, Any], host_messages: list, notes: list[str]) -> dict[str, Any]:
    """Field repairs shared by the success and failure paths; returns only what must change."""
    fields: dict[str, Any] = {}
    final = result.get("final_response")
    if final is not None and not isinstance(final, str):
        fields["final_response"] = str(final)
        notes.append("final_response<-str")
    elif "final_response" not in result:
        fields["final_response"] = None
    if not isinstance(result.get("messages"), list):
        fields["messages"] = host_messages
    if "agent_persisted" in result and not isinstance(result["agent_persisted"], bool):
        fields["agent_persisted"] = False
        notes.append("agent_persisted<-bool")
    return fields


def _failure(runtime: str, result: Any, host_messages: list, violations: list[str], reason: str) -> dict[str, Any]:
    logger.warning("runtime %s returned a non-conforming turn result (%s)", runtime, ", ".join(violations))
    out = dict(result) if isinstance(result, dict) else {}
    notes: list[str] = []
    out.update(_repair_shape(out, host_messages, notes))
    out.update({
        "completed": False, "partial": True, "interrupted": bool(out.get("interrupted", False)),
        "error": f"Runtime {runtime!r} returned a turn result without {reason}; not treating the turn as completed.",
        RESULT_VIOLATIONS_KEY: violations,
    })
    out.setdefault("api_calls", 0)
    if notes:
        out[RESULT_NORMALIZED_KEY] = [*notes, *out.get(RESULT_NORMALIZED_KEY, [])]
    return out


def normalize_turn_result(runtime: str, result: Any, host_messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a runtime's result once at dispatch (see the module docstring for the compatibility policy)."""
    if not isinstance(result, dict):
        return _failure(runtime, result, host_messages, ["result"], f"a dict ({type(result).__name__} given)")
    notes: list[str] = []
    completed = result.get("completed")
    if not isinstance(completed, bool):
        partial = result.get("partial")
        if "completed" not in result and isinstance(partial, bool):
            completed = not partial
            notes.append("completed<-partial")
        else:
            return _failure(runtime, result, host_messages, ["completed"], "a boolean `completed`")
    fields = _repair_shape(result, host_messages, notes)
    if "completed" not in result:
        fields["completed"] = completed
    for key, default in (("partial", not completed), ("interrupted", False), ("error", None), ("api_calls", 0)):
        if key not in result:
            fields[key] = default
    if notes:
        fields[RESULT_NORMALIZED_KEY] = [*notes, *result.get(RESULT_NORMALIZED_KEY, [])]
    if fields:
        result.update(fields)
    return result


def settle_turn_persistence(agent: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Make ``agent_persisted`` truthful: True means the session DB holds this turn's rows and nobody else writes them."""
    if result.get("agent_persisted") is True:
        return result  # the runtime owns it; never write again
    flush = getattr(agent, "_flush_messages_to_session_db", None)
    written = None
    if callable(flush):
        try:
            written = flush(result["messages"])
        except Exception:
            logger.warning("host persistence of a runtime turn failed", exc_info=True)
            written = False
    result["agent_persisted"] = written is True
    return result


def finish_runtime_turn(agent: Any, runtime: str, result: Any, host_messages: list[dict[str, Any]]) -> dict[str, Any]:
    """The single dispatch-boundary step: validate the runtime's result, then settle who persisted its rows."""
    result = normalize_turn_result(runtime, result, host_messages)
    from agent.runtime_host_helpers import native_output_text
    from agent.turn_finalizer import public_pre_transform
    result["final_response"] = native_output_text(agent, result.get("final_response"))
    recorded = getattr(agent, "_llm_output_transform", None)
    if isinstance(recorded, tuple) and len(recorded) == 3 and recorded[0] == getattr(agent, "_current_turn_id", None):
        result.update(response_transformed=recorded[1], pre_transform_response=public_pre_transform(agent, recorded[2]))
    return settle_turn_persistence(agent, result)
