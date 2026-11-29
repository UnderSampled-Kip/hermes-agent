"""Ordinary Hermes execution: what ``HermesRuntime.run_turn`` (agent/agent_runtime.py) runs for a turn.

The host (``agent.conversation_loop``) admits and prepares the turn (lease, ``TurnContext``, system prompt, user
row) and dispatches it to the selected runtime; for ordinary Hermes that is ``run_turn`` here, which owns what is
Hermes-specific below the runtime interface: building a primary client whose construction an external-runtime
selection deferred, the per-turn loop state, the model/tool iteration (phase helpers in ``agent/turn_*.py``) and
the Hermes finalization of the result. Native runtimes (Codex app-server, Claude Code, plugins) are siblings that
never enter this module."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field, fields
from typing import Any, Optional

from agent.turn_retry_state import TurnRetryState
from agent.turn_scripted_prelude import Prelude, play_prelude
# Phase helpers of the turn loop, bound at import so a source-tree swap cannot load a
# skewed phase mid-turn.
from agent.turn_api_call import handle_api_interrupt, nous_rate_limit_guard, perform_api_call
from agent.turn_api_error import handle_api_error
from agent.turn_api_request import build_api_request
from agent.turn_final_response import finish_text_response
from agent.turn_finalizer import finalize_turn
from agent.turn_iteration_prep import (
    announce_api_call,
    apply_retry_restarts,
    begin_iteration,
    prepare_iteration,
)
from agent.turn_loop_errors import handle_outer_loop_error
from agent.turn_preflight_gate import run_preflight_gate
from agent.turn_proactive_prune import route_change_offload
from agent.turn_request_assembly import assemble_api_request
from agent.turn_response_check import check_api_response
from agent.turn_response_intake import normalize_model_response
from agent.turn_tool_round import run_tool_round

# Wire modes whose primary client is not the OpenAI SDK client (anthropic_messages, Bedrock boto3).
_NON_OPENAI_CLIENT_MODES = frozenset({"anthropic_messages", "bedrock_converse"})


def run_turn(
    agent: Any,
    *,
    context: Any,
    system_message: Optional[str] = None,
    moa_config: Optional[dict[str, Any]] = None,
    prelude: Optional[Prelude] = None,
    api_call_count: int = 0,
) -> dict[str, Any]:
    """Execute one host-prepared turn (``agent.turn_context.TurnContext``) as ordinary Hermes.

    ``api_call_count`` seeds the turn's API-call accounting when Hermes continues a turn another runtime started
    (the Codex app-server fallback). The returned dict is the turn result the host exports."""
    # Hermes per-turn execution state (the gateway caches agents across turns): the thinking-only-truncation
    # one-shot must not survive an interrupted turn; credential-pool refresh tallies cap same-entry refreshes on a
    # persistent 401 (#26080).
    agent._ephemeral_reasoning_off = False
    agent._auth_pool_refresh_counts = {}
    s = _LoopState(
        system_message=system_message, moa_config=moa_config, api_call_count=api_call_count,
        max_compression_attempts=getattr(agent, "max_compression_attempts", 3),
        **{f.name: getattr(context, f.name.lstrip("_")) for f in fields(_LoopState) if f.name in _CTX_FIELDS},
    )
    if context.plugin_block_message:
        from agent.turn_context import PRE_LLM_BLOCK_EXIT_REASON
        s.final_response, s._turn_exit_reason = context.plugin_block_message, PRE_LLM_BLOCK_EXIT_REASON
        return finalize_turn(agent, **{
            name: getattr(s, name)
            for name in inspect.signature(finalize_turn).parameters if name != "agent"
        })
    _ensure_primary_client(agent)
    return _iterate(agent, s, prelude)


def _ensure_primary_client(agent: Any) -> None:
    """Build the OpenAI-wire primary client whose construction agent init deferred because an external runtime was
    selected. A route that installed its own client since (fallback, model switch, primary restore) is kept."""
    if not getattr(agent, "_primary_client_deferred", False):
        return
    agent._primary_client_deferred = False
    if agent.client is None and agent._client_kwargs and agent.api_mode not in _NON_OPENAI_CLIENT_MODES:
        with agent._openai_client_lock():
            agent.client = agent._create_openai_client(agent._client_kwargs, reason="hermes_runtime", shared=True)


@dataclass
class _LoopState:
    """Every local the turn loop threads through the phase helpers in ``agent/turn_*.py``.

    Helpers take the loop locals they need as keyword arguments named like these fields and
    return a verdict whose non-``action``/``result`` fields carry the same names;
    :func:`_run_phase` passes and copies them back by name, so a new helper input/output
    needs a field here and nothing else. Per-iteration slots are rebound by the phases
    before any later phase reads them, exactly as the former inline locals were."""

    # Fixed for the turn.
    user_message: Any
    system_message: Any
    moa_config: Any
    original_user_message: Any
    conversation_history: Any
    effective_task_id: Any
    turn_id: Any
    _should_review_memory: Any
    _plugin_user_context: Any
    _ext_prefetch_cache: Any
    # Turn-scoped state (rebound by the phases).
    messages: Any
    active_system_prompt: Any
    current_turn_user_idx: Any
    _preflight_compression_blocked: Any
    # Compression attempt cap shared by the pre-API gate, 413 handlers and post-tool compaction:
    # a consecutive-ineffective-attempt backstop, rearmed only after a provider response
    # reports a prompt below threshold.
    max_compression_attempts: Any
    api_call_count: int = 0
    final_response: Any = None
    interrupted: bool = False
    failed: bool = False
    codex_ack_continuations: int = 0
    length_continue_retries: int = 0
    # Backstop for the refunding restarts (redirect / rebuilt-for-fallback). Unlike
    # ``retry_count`` (rebound to 0 each iteration) this survives across iterations until a
    # response arrives, so a runaway interrupt/redirect that keeps re-arming a restart flag
    # cannot refund the iteration budget forever and hold the turn lease indefinitely.
    restart_count: int = 0
    _outer_error_count: int = 0  # outer-loop exceptions this turn (#92450), see _MAX_OUTER_LOOP_ERRORS
    truncated_tool_call_retries: int = 0
    truncated_response_parts: list[tuple[str, bool]] = field(default_factory=list)
    compression_attempts: int = 0
    _last_preflight_pressure: Optional[int] = None
    # A provider overflow outweighs the rough-estimate calibration that defers preflight after
    # compaction: stays armed until the rebuilt request is below the threshold.
    _provider_overflow_recovery_pending: bool = False
    # A compression host-timeout ended the turn; finalize reuses the gateway context-recovery
    # contract (error/partial/compression_exhausted) (#98722).
    _compression_timeout_exhausted: bool = False
    _turn_exit_reason: str = "unknown"  # diagnostic: why the loop ended
    # Answer held back by a verification gate (best user-facing result if the continuation
    # exhausts the budget) and whether it was streamed as interim; ``_response_was_previewed``
    # is set ONLY if it becomes the final response (#65919).
    _pending_verification_response: Any = None
    _pending_verification_response_previewed: bool = False
    # MoA guidance retained across a pre-API compression, rebased next iteration (no second fan-out).
    pending_moa_prepared_request: Any = None
    # Per-iteration slots.
    request_logger: Any = None
    api_messages: Any = None
    tools_for_api: Any = None
    _moa_prepared_request: Any = None
    approx_tokens: Any = None
    request_pressure_tokens: Any = None
    total_chars: Any = None
    thinking_spinner: Any = None
    api_start_time: Any = None
    retry_count: int = 0
    max_retries: Any = None
    _retry: Any = None
    finish_reason: str = "stop"
    response: Any = None  # None when every retry failed
    api_kwargs: Any = None  # None until built; read by the except handlers
    api_request_id: Any = None
    _original_api_kwargs: Any = None
    _llm_middleware_trace: Any = None
    api_duration: Any = None
    assistant_message: Any = None


# _LoopState fields seeded from TurnContext (same name minus the leading underscore).
_CTX_FIELDS = frozenset({
    "user_message", "original_user_message", "conversation_history", "effective_task_id", "turn_id",
    "_should_review_memory", "_plugin_user_context", "_ext_prefetch_cache", "messages",
    "active_system_prompt", "current_turn_user_idx", "_preflight_compression_blocked",
})
# Keyword names each phase helper takes (minus ``agent``), cached per function object.
_PHASE_PARAMS: dict[Any, tuple] = {}
# Verdict fields the loop latches (only ever sets True) instead of copying back:
# ``handle_api_error`` reports overflow recovery per call and must not clear an earlier arm.
_LATCHED_VERDICT_FIELDS = {"handle_api_error": frozenset({"_provider_overflow_recovery_pending"})}


def _run_phase(fn, agent, state: _LoopState, **extra):
    """Call phase helper ``fn`` with the loop locals it names, copy its verdict fields back.

    ``extra`` supplies non-state arguments (the caught exception). Returns the verdict so
    the caller can act on ``.action`` / ``.result``."""
    params = _PHASE_PARAMS.get(fn)
    if params is None:
        params = _PHASE_PARAMS[fn] = tuple(p for p in inspect.signature(fn).parameters if p != "agent")
    verdict = fn(agent, **{n: extra[n] if n in extra else getattr(state, n) for n in params})
    latched = _LATCHED_VERDICT_FIELDS.get(getattr(fn, "__name__", ""), ())
    for f in fields(verdict):
        if f.name in ("action", "result"):
            continue
        value = getattr(verdict, f.name)
        if f.name not in latched:
            setattr(state, f.name, value)
        elif value:
            setattr(state, f.name, True)
    return verdict


def _run_api_retry_loop(agent, s: _LoopState) -> Optional[dict[str, Any]]:
    """One API call with its retry/recovery loop (guard → build → call → check, error handlers).

    Returns a turn result dict when a phase ends the turn, else None once the loop is left
    (success, a restart armed on ``s._retry``, interrupt, or retries exhausted)."""
    while s.retry_count < s.max_retries:
        _ng = _run_phase(nous_rate_limit_guard, agent, s)
        if _ng.action == "return":
            return _ng.result
        if _ng.action == "break":
            return None
        try:
            _run_phase(build_api_request, agent, s)
            if _run_phase(perform_api_call, agent, s).action == "break":
                return None
            _rc = _run_phase(check_api_response, agent, s)
            if _rc.action == "return":
                return _rc.result
            if _rc.action == "break":
                return None
        except InterruptedError:
            if _run_phase(handle_api_interrupt, agent, s).action == "break":
                return None
        except Exception as api_error:
            _ae = _run_phase(handle_api_error, agent, s, api_error=api_error)
            if _ae.action == "return":
                return _ae.result
            if _ae.action == "break":
                return None
    return None


def _iterate(agent: Any, s: _LoopState, prelude: Optional[Prelude]) -> dict[str, Any]:
    _prelude_action, _prelude_result = play_prelude(agent, s, prelude)
    if _prelude_action == "return":
        return _prelude_result
    while _prelude_action != "break" and (
        (s.api_call_count < agent.max_iterations and agent.iteration_budget.remaining > 0) or agent._budget_grace_call
    ):
        if _run_phase(begin_iteration, agent, s).action == "break":
            break
        _run_phase(prepare_iteration, agent, s)
        _run_phase(route_change_offload, agent, s)
        _run_phase(assemble_api_request, agent, s)
        _pg = _run_phase(run_preflight_gate, agent, s)
        if _pg.action == "return":
            return _pg.result
        if _pg.action == "break":
            break
        if _pg.action == "continue":
            continue
        _run_phase(announce_api_call, agent, s)

        s.api_start_time, s.retry_count, s.max_retries = time.time(), 0, agent._api_max_retries
        s._retry, s.finish_reason, s.response, s.api_kwargs = TurnRetryState(), "stop", None, None
        s.api_request_id = agent._current_api_request_id = f"{s.turn_id}:api:{s.api_call_count}"

        early_result = _run_api_retry_loop(agent, s)
        if early_result is not None:
            return early_result

        _rs = _run_phase(apply_retry_restarts, agent, s)
        if _rs.action == "break":
            break
        if _rs.action == "continue":
            continue

        try:
            _ri = _run_phase(normalize_model_response, agent, s)
            if _ri.action == "return":
                return _ri.result
            if _ri.action == "continue":
                continue
            _v = _run_phase(
                run_tool_round if s.assistant_message.tool_calls else finish_text_response, agent, s
            )
            if _v.action == "return":
                return _v.result
            if _v.action == "break":
                break
            if _v.action == "continue":
                continue
        except Exception as e:  # health: allow BLE001 -- outer-loop boundary moved unchanged from _run_conversation_turn; handle_outer_loop_error logs logger.exception
            if _run_phase(handle_outer_loop_error, agent, s, e=e).action == "break":
                break

    # Post-loop finalization lives in agent/turn_finalizer.finalize_turn.
    result = finalize_turn(agent, **{
        name: getattr(s, name)
        for name in inspect.signature(finalize_turn).parameters if name != "agent"
    })
    if s._compression_timeout_exhausted:
        from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE
        # Reuse the gateway's context-recovery contract: transcript stays intact while
        # future input can move to a clean session (#98722).
        result.update(error=_COMPRESSION_TIMEOUT_FINAL_RESPONSE, partial=True, compression_exhausted=True)
    return result
