"""Hermes tool policy shared by the native runtimes whose own model calls Hermes tools.

Runtime plugins (Codex app-server's dynamic tools, Claude Code's SDK MCP tools; both through ``NativeHost.execute_tool``) differ only on their
wire: the result shape and the refusal wording. Which schemas are exposed, and how one call is authorized, charged,
executed, committed and checked (and which tools native background work may still run), is one policy and lives here.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Sequence

NOT_ENABLED = "not_enabled"
BAD_ARGUMENTS = "bad_arguments"
NO_IDENTITY = "no_identity"
INTERRUPTED = "interrupted"
BUDGET_EXHAUSTED = "budget_exhausted"
INVALID_CALL = "invalid_call"
PERSISTENCE_FAILED = "persistence_failed"
NEEDS_LIVE_TURN = "needs_live_turn"
# The runtime cannot continue after these: the budget is spent, or the transcript no longer matches what ran.
FATAL = frozenset({BUDGET_EXHAUSTED, PERSISTENCE_FAILED})


def tool_catalog(agent) -> tuple[list[dict], dict[str, str], str]:
    """Freeze exactly the agent's authorized schemas; prefix names to avoid native built-ins.

    Codex binds its thread to the fingerprint: changing these bytes silently starts a new native thread."""
    tools, names = [], {}
    for schema in getattr(agent, "tools", None) or []:
        function = schema.get("function") or {}
        name = function.get("name")
        if schema.get("type") != "function" or not isinstance(name, str) or not name:
            continue
        wire_name = "hermes_" + name
        if len(wire_name) > 64:
            wire_name = "hermes_" + name[:40] + "_" + hashlib.sha256(name.encode()).hexdigest()[:16]
        if wire_name in names:
            continue
        names[wire_name] = name
        tools.append({
            "name": wire_name,
            "description": function.get("description") or "",
            "inputSchema": deepcopy(function.get("parameters") or {"type": "object", "properties": {}}),
        })
    fingerprint = hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return tools, names, fingerprint


def enabled_name(agent, names: dict[str, str], wire_name: Any) -> str | None:
    """The Hermes name for ``wire_name`` if the catalog has it AND the session still authorizes it now."""
    name = names.get(wire_name)
    return name if name is not None and name in agent.valid_tool_names else None


@dataclass
class ToolOutcome:
    """``refusal`` is None when the tool ran. ``committed`` are the exact rows the executor persisted (for a
    persistence failure too), so a runtime's turn-end projection cannot insert them twice."""
    refusal: str | None = None
    content: Any = ""
    failed: bool = False
    committed: list[dict] = field(default_factory=list)

    @property
    def fatal(self) -> bool:
        return self.refusal in FATAL


def _same_json(raw: Any, value: Any) -> bool:
    """``raw`` is JSON text for exactly ``value`` (compared as JSON, so ``true`` is not ``1``)."""
    try:
        decoded = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return False
    return decoded is not None and json.dumps(decoded, sort_keys=True) == json.dumps(value, sort_keys=True)


def _opened_call(row: Any, name: str, arguments: dict) -> dict | None:
    """The host's assistant row for a runtime-projected call, or None unless ``row`` opens exactly the call that runs.

    The runtime contributes only its native call id, its byte form of the arguments (which must decode to the
    arguments that run) and the reasoning a durable row keeps. Role, content, the Hermes name and every bookkeeping
    key (persistence markers, row ids, scaffolding flags) are the host's."""
    from agent.session_persistence import _ROW_REASONING_KEYS
    ok = isinstance(row, dict) and row.get("role") == "assistant" and row.get("content") is None
    calls = row.get("tool_calls") if ok else None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    call_id, function = calls[0].get("id"), calls[0].get("function")
    raw = function.get("arguments") if isinstance(function, dict) else None
    if not isinstance(call_id, str) or not call_id or not _same_json(raw, arguments):
        return None
    opened = {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}]}
    opened.update((key, row[key]) for key in _ROW_REASONING_KEYS if row.get(key) is not None)
    return opened


def execute(agent, names: dict[str, str], messages: list[dict], effective_task_id: str, wire_name: Any,
            arguments: Any, call_id: Any, *, projected: Sequence[dict] = (),
            before_dispatch: Callable[[], None] | None = None,
            open_call: Callable[[], Any] | None = None) -> ToolOutcome:
    """Run one call through the ordinary sequential policy/commit pipeline, in its profile scope.

    ``messages`` are the turn's rows and ``projected`` the native rows already projected after them.
    ``before_dispatch`` runs once the call is enabled and well-formed, before the interrupt and budget checks.
    ``open_call()`` returns the assistant row that opens the call when the runtime projects it itself (native id,
    pending reasoning); it runs only once the call is charged, and a row that does not open exactly this call is
    refused (``INVALID_CALL``) with the iteration given back and nothing run."""
    name = enabled_name(agent, names, wire_name)
    if name is None:
        return ToolOutcome(NOT_ENABLED)
    if not isinstance(arguments, dict):
        return ToolOutcome(BAD_ARGUMENTS)
    if not isinstance(call_id, str) or not call_id:
        return ToolOutcome(NO_IDENTITY)
    if before_dispatch is not None:
        before_dispatch()
    if agent._interrupt_requested:
        return ToolOutcome(INTERRUPTED)
    if not agent.iteration_budget.consume():
        return ToolOutcome(BUDGET_EXHAUSTED)

    encoded = json.dumps(arguments, ensure_ascii=False)
    if open_call is None:
        assistant = {"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": encoded},
        }]}
    else:
        assistant = _opened_call(open_call(), name, arguments)
        if assistant is None:
            agent.iteration_budget.refund()
            return ToolOutcome(INVALID_CALL)
    call = SimpleNamespace(id=assistant["tool_calls"][0]["id"], function=SimpleNamespace(name=name, arguments=encoded))
    history = [*messages, *projected, assistant]
    first_new = len(history) - 1
    from agent.tool_executor import execute_tool_calls_sequential
    from tools.connectors.turn import agent_connection_surface, scoped_connection_surface
    was_executing = agent._executing_tools
    agent._executing_tools = True
    try:
        with scoped_connection_surface(agent_connection_surface(agent)):
            execute_tool_calls_sequential(
                agent, SimpleNamespace(tool_calls=[call]), history, effective_task_id, finalize=False,
            )
    finally:
        agent._executing_tools = was_executing
    committed = history[first_new:]
    result = next((row for row in committed if row.get("role") == "tool" and row.get("tool_call_id") == call.id), None)
    if result is None or getattr(agent, "_incremental_persistence_failed", False):
        return ToolOutcome(PERSISTENCE_FAILED, committed=committed)
    from agent.display import _detect_tool_failure
    content = result.get("content") or ""
    return ToolOutcome(content=content, failed=bool(_detect_tool_failure(name, content)[0]), committed=committed)


def execute_background(agent, names: dict[str, str], effective_task_id: str, wire_name: Any, arguments: Any,
                       call_id: Any) -> ToolOutcome:
    """One registry tool for native background work whose launching turn has ended (its session lease is valid).

    Registry dispatch only: through the same ``handle_function_call`` (hooks, approvals keyed by the lease's route)
    as a live turn, but with no transcript commit, no turn iteration budget and no agent-bound executor, since there
    is no live turn to own those. Tools that need one are refused (``NEEDS_LIVE_TURN``), not run."""
    name = enabled_name(agent, names, wire_name)
    if name is None:
        return ToolOutcome(NOT_ENABLED)
    if not isinstance(arguments, dict):
        return ToolOutcome(BAD_ARGUMENTS)
    if not isinstance(call_id, str) or not call_id:
        return ToolOutcome(NO_IDENTITY)
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS
    memory_manager = getattr(agent, "_memory_manager", None)
    if (name in INLINE_TOOL_EXECUTORS or name == "delegate_task"
            or name in (getattr(agent, "_context_engine_tool_names", None) or ())
            or (memory_manager and memory_manager.has_tool(name))):
        return ToolOutcome(NEEDS_LIVE_TURN, content=name)
    import model_tools
    content = model_tools.handle_function_call(
        name, arguments, effective_task_id, tool_call_id=call_id, session_id=getattr(agent, "session_id", "") or "",
        enabled_tools=list(agent.valid_tool_names) or None,
        enabled_toolsets=getattr(agent, "enabled_toolsets", None), disabled_toolsets=getattr(agent, "disabled_toolsets", None))
    from agent.display import _detect_tool_failure
    return ToolOutcome(content=content, failed=bool(_detect_tool_failure(name, content)[0]))
