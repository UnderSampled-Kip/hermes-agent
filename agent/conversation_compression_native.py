"""``compress_context`` entry for sessions owned by a native runtime (a plugin's own session or thread).

Split out of ``agent/conversation_compression.py`` (code-health size/complexity ratchet). Such a runtime owns
the authoritative session, so a checkpoint-required attempt is refused (no truthful pre-compaction boundary)
and Hermes never substitutes its own summary."""

from __future__ import annotations

from typing import Any, Optional


def compress_native_runtime(
    agent: Any, messages: list, system_message: str, *, attempt: Any, checkpoint_required: bool,
    approx_tokens: Optional[int], task_id: str, force: bool, commit_fence: Any = None,
) -> Optional[tuple[list, str]]:
    """``None`` for ordinary Hermes; the runtime's native ``(messages, system_prompt)`` for an external runtime,
    admitted like a turn and run under the attempt's commit fence (a hard-cancelled or timed-out caller never starts
    a native compaction)."""
    from agent.agent_runtime import begin_runtime_turn, end_runtime_turn, turn_runtime
    from agent.conversation_compression_checkpoint import _checkpoint_blocked
    from agent.conversation_compression_telemetry import _emit_bypassed_attempt_telemetry
    from hermes_cli.runtime_provider import RuntimeSelectionError
    try:
        runtime = turn_runtime(agent)
    except RuntimeSelectionError as exc:  # a removed runtime's session is never summarised by Hermes instead
        raise _checkpoint_blocked(str(exc)) from exc
    if not runtime.api_mode:
        return None
    route = runtime.name
    if checkpoint_required:
        blocked = _checkpoint_blocked(
            f"{route} owns the authoritative session and does not expose a truthful pre-compaction transcript boundary"
        )
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status="aborted", failure_class=f"exception:{type(blocked).__name__}",
            approx_tokens=approx_tokens, route=route, attempt_seed=attempt.seed,
        )
        raise blocked
    # Admitted like a turn: a retired generation never compacts on torn-down resources, and a running compaction
    # is active work that refuses plugin unload.
    if not begin_runtime_turn(agent, runtime, "native_compaction"):
        raise _checkpoint_blocked(f"{route} was unloaded or replaced (plugin reload); release or close its session")
    try:
        if commit_fence is not None and not commit_fence.begin_commit(getattr(agent, "_hard_interrupt_requested", None)):
            attempt.restore_compressor(agent.context_compressor)
            _emit_bypassed_attempt_telemetry(
                agent, attempt.started_at, commit_status="aborted", failure_class="commit_fence_cancelled",
                approx_tokens=approx_tokens, route=route, attempt_seed=attempt.seed,
            )
            from agent.conversation_compression import _existing_system_prompt
            return messages, _existing_system_prompt(agent, system_message)
        try:
            native = runtime.compact(
                agent, messages=messages, system_message=system_message, approx_tokens=approx_tokens, task_id=task_id,
                force=force, started_at=attempt.started_at, attempt_seed=attempt.seed)
        finally:
            if commit_fence is not None:
                commit_fence.finish_commit()
    finally:
        end_runtime_turn(agent)
    if native is None:  # the runtime exposes no native compaction: refuse, never substitute a Hermes summary
        raise _checkpoint_blocked(f"{route} owns the authoritative session and exposes no native compaction")
    return native


def compact_native_now(agent: Any, *, task_id: str, runtime_name: str, manual: Any = None) -> Any:
    """Manual compaction of the conversation's OWN native session by its runtime's compactor (forced past the
    automatic-compaction policy gate; Hermes never substitutes a summary and keeps its transcript mirror). Returns the
    attempt's ``NativeCompactionOutcome``: ``committed`` only once the runtime confirmed a compaction. ``runtime_name``:
    the runtime the configuration selected; an agent currently on another route (a fallback or switch) is refused
    without an attempt, so no other compactor runs instead. A refusal before the attempt started (plugin reload,
    checkpoint policy) raises. ``manual``: the caller's ``ManualNativeCompaction`` (a stop handle), else a fresh one;
    either way the caller reports the outcome, so the host emits no warning of its own."""
    from agent.agent_runtime import turn_runtime
    from agent.native_runtime_host import ManualNativeCompaction, NativeCompactionOutcome
    current = turn_runtime(agent)
    if current.name != runtime_name:
        return NativeCompactionOutcome("blocked", "route_mismatch", (
            f"it is currently on the {current.display_name or current.name} route; try again after the next turn"))
    agent._native_compaction_outcome = None
    agent._manual_native_compaction = manual if isinstance(manual, ManualNativeCompaction) else ManualNativeCompaction()
    try:
        agent._compress_context([], "", force=True, task_id=task_id)
    finally:
        agent._manual_native_compaction = None
    outcome = getattr(agent, "_native_compaction_outcome", None)
    if isinstance(outcome, NativeCompactionOutcome):
        return outcome
    return NativeCompactionOutcome("failed", None, "the runtime reported no compaction outcome")
