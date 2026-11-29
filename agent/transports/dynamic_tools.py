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
# A direct catalog's ``tool_call`` named a tool the catalog lists itself (``content`` is that tool's wire name).
LISTED_DIRECTLY = "listed_directly"
# Where a fixed catalog puts the curated cold tools: Codex refuses ``deferLoading`` outside a namespace.
DEFERRED_NAMESPACE = "hermes_more"
# The runtime cannot continue after these: the budget is spent, or the transcript no longer matches what ran.
FATAL = frozenset({BUDGET_EXHAUSTED, PERSISTENCE_FAILED})


def _wire_tool(schema: dict, names: dict[str, str]) -> dict | None:
    """The wire form of one function schema, recorded in ``names`` (None: not a function, or its name is taken)."""
    function = schema.get("function") or {}
    name = function.get("name")
    if schema.get("type") != "function" or not isinstance(name, str) or not name:
        return None
    wire_name = "hermes_" + name
    if len(wire_name) > 64:
        wire_name = "hermes_" + name[:40] + "_" + hashlib.sha256(name.encode()).hexdigest()[:16]
    if wire_name in names:
        return None
    names[wire_name] = name
    return {
        "name": wire_name,
        "description": function.get("description") or "",
        "inputSchema": deepcopy(function.get("parameters") or {"type": "object", "properties": {}}),
    }


def tool_catalog(agent, *, direct: bool = False, fixed: bool = False,
                 defer: bool = True) -> tuple[list[dict], dict[str, str], str]:
    """Freeze exactly the agent's authorized schemas; prefix names to avoid native built-ins.

    ``direct``: the runtime defers schemas itself, so the tools Tool Search keeps behind ``tool_call`` are listed too,
    each under its own name with its real schema (``_direct_schemas``).

    ``fixed`` (with ``direct``): the runtime cannot change its list once a session started (Codex's ``dynamicTools``),
    so the bridge stays for what arrives later and, with ``defer``, the curated cold tools follow in a ``deferLoading``
    namespace (``_fixed_schemas``); ``names`` stays flat, a namespaced call is keyed by its tool name alone.

    A Codex thread keeps the list it was started with: these bytes changing never replaces a thread, the plugin says so
    or, once the thread carries the bridge, has nothing to say."""
    deferred: list[dict] = []
    if fixed:
        schemas, deferred = _fixed_schemas(agent, defer)
    else:
        schemas = _direct_schemas(agent) if direct else getattr(agent, "tools", None) or []
    tools, names = [], {}
    tools.extend(tool for tool in (_wire_tool(schema, names) for schema in schemas) if tool)
    namespaced = [tool for tool in (_wire_tool(schema, names) for schema in deferred) if tool]
    if namespaced:
        # Codex refuses a list that mixes typed entries with untyped ones (``normalize_dynamic_tool_specs``).
        tools = [{"type": "function", **tool} for tool in tools]
        tools.append({"type": "namespace", "name": DEFERRED_NAMESPACE, "description": "Rarely used Hermes tools.",
                      "tools": [{"type": "function", **tool, "deferLoading": True} for tool in namespaced]})
    fingerprint = hashlib.sha256(json.dumps(tools, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return tools, names, fingerprint


def _deferred_names(agent) -> frozenset[str]:
    """The tools this session reaches only through Tool Search's ``tool_call``, now: the universe the executor's
    unwrap admits (the session's toolsets, re-read per registry generation), minus the session's own drops. Empty when
    the session has no ``tool_call``."""
    from tools.tool_search_catalog import TOOL_CALL_NAME
    valid = getattr(agent, "valid_tool_names", None) or set()
    if TOOL_CALL_NAME not in valid:
        return frozenset()
    from agent.tool_executor import _tool_search_scoped_names
    from toolsets import agent_tool_drops
    return _tool_search_scoped_names(agent) - valid - agent_tool_drops(agent)


def _uncollapsed(agent, current: list[dict], deferred: frozenset[str]) -> tuple[list[dict], list[dict]]:
    """``current`` without the bridge, and the ``deferred`` tools' real (sanitized, dynamic) schemas from the same
    uncollapsed catalog ``tool_call`` validates against."""
    import model_tools
    from tools import tool_search as ts
    uncollapsed = model_tools.get_tool_definitions(
        enabled_toolsets=getattr(agent, "enabled_toolsets", None),
        disabled_toolsets=getattr(agent, "disabled_toolsets", None), quiet_mode=True, skip_tool_search_assembly=True,
    ) or []
    kept = [t for t in current if not ts.is_bridge_tool((t.get("function") or {}).get("name") or "")]
    return kept, [t for t in uncollapsed if (t.get("function") or {}).get("name") in deferred]


def _direct_schemas(agent) -> list[dict]:
    """The agent's schemas with every deferred tool listed in place of the bridge (``tool_catalog(direct=True)``).

    The eager tools keep their bytes and order; the deferred ones follow. The bridge stays only where something cannot
    be listed: remote connector tools and MCP servers connected mid-turn, both reached through
    ``manage_connections``'s scope; it then carries no listing of tools that are listed here."""
    current = list(getattr(agent, "tools", None) or [])
    deferred = _deferred_names(agent)
    if not deferred:
        return current
    from tools import tool_search as ts
    from tools.connectors.search import connections_in_scope
    kept, listed = _uncollapsed(agent, current, deferred)
    bridge = ts.bridge_tool_schemas(0, connections_granted=True) if connections_in_scope(current) else []
    for schema in bridge:
        if schema["function"]["name"] == ts.TOOL_CALL_NAME:
            schema["function"]["description"] += (
                " Here only for `connectors__` tools and tools not in your tool list: every other Hermes tool is "
                "listed under its own name; call it directly.")
    return kept + listed + bridge


def _fixed_schemas(agent, defer: bool) -> tuple[list[dict], list[dict]]:
    """(listed, deferred) schemas of a list frozen at session start (``tool_catalog(fixed=True)``).

    Every tool known now is listed as in ``_direct_schemas``, except that the session's bridge always stays: it is the
    only way to a tool that arrives later (Codex accepts ``dynamicTools`` on ``thread/start`` alone), so it follows
    every session that has one. A session without one has no deferred tools and nothing in scope that could arrive; its
    list is the ordinary one. With ``defer``, the tools on Hermes' curated cold list are returned apart, and the bridge
    names them: Codex's prompt does not."""
    current = list(getattr(agent, "tools", None) or [])
    deferred = _deferred_names(agent)
    if not deferred:
        return current, []
    from tools import tool_search as ts
    from tools.connectors.search import connections_in_scope
    kept, listed = _uncollapsed(agent, current, deferred)
    cold = ts.load_config_readonly().effective_defer_tools if defer else frozenset()
    named = sorted(name for name in deferred if name in cold)
    connections = connections_in_scope(current)
    bridge = ts.bridge_tool_schemas(0, connections_granted=connections, subject=(
        "Search tools that loaded after this thread started" + (", and remote connector tools. " if connections else ". ")))
    for schema in bridge:
        function = schema["function"]
        if function["name"] == ts.TOOL_SEARCH_NAME and named:
            function["description"] += (f" Already callable without this bridge: {', '.join(named)}; find them in "
                                        "`ALL_TOOLS` inside `exec`, or with Codex's own `tool_search`.")
        if function["name"] == ts.TOOL_CALL_NAME:
            function["description"] += (
                f" Here only for {'`connectors__` tools and ' if connections else ''}tools that loaded after this "
                "thread started: every other Hermes tool is this thread's own; call it directly.")
    return (kept + [t for t in listed if t["function"]["name"] not in cold] + bridge,
            [t for t in listed if t["function"]["name"] in cold])


def _listed_directly(names: dict[str, str], name: str, arguments: dict) -> str | None:
    """The wire name of a tool a direct catalog lists itself that this ``tool_call`` names (refused: the runtime's
    own permission rules and the transcript then always see the real tool), else None."""
    from tools.tool_search import TOOL_CALL_NAME, is_bridge_tool, normalize_tool_call_entries
    if name != TOOL_CALL_NAME:
        return None
    entries, _err = normalize_tool_call_entries(arguments)
    listed = {hermes: wire for wire, hermes in names.items() if not is_bridge_tool(hermes)}
    return next((listed[entry["name"]] for entry in entries or () if entry.get("name") in listed), None)


def enabled_name(agent, names: dict[str, str], wire_name: Any) -> str | None:
    """The Hermes name for ``wire_name`` if the catalog has it AND the session still authorizes it now."""
    name = names.get(wire_name)
    return name if name is not None and name in agent.valid_tool_names else None


def authorized_name(agent, names: dict[str, str], wire_name: Any, *, direct: bool = False) -> str | None:
    """``enabled_name``; for a direct catalog (``tool_catalog(direct=True)``) also a tool the session reaches only
    through ``tool_call`` now, which that catalog lists under its own name."""
    name = enabled_name(agent, names, wire_name)
    if name is not None or not direct:
        return name
    name = names.get(wire_name)
    return name if name is not None and name in _deferred_names(agent) else None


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
            open_call: Callable[[], Any] | None = None, direct: bool = False) -> ToolOutcome:
    """Run one call through the ordinary sequential policy/commit pipeline, in its profile scope.

    ``messages`` are the turn's rows and ``projected`` the native rows already projected after them.
    ``before_dispatch`` runs once the call is enabled and well-formed, before the interrupt and budget checks.
    ``open_call()`` returns the assistant row that opens the call when the runtime projects it itself (native id,
    pending reasoning); it runs only once the call is charged, and a row that does not open exactly this call is
    refused (``INVALID_CALL``) with the iteration given back and nothing run. ``direct``: the catalog was built with
    ``tool_catalog(direct=True)``; a deferred tool then runs under its own name, exactly as the ``tool_call`` unwrap
    runs it (same scope, hooks, approvals and dispatch; the runtime validated the arguments against its schema)."""
    name = authorized_name(agent, names, wire_name, direct=direct)
    if name is None:
        return ToolOutcome(NOT_ENABLED)
    if not isinstance(arguments, dict):
        return ToolOutcome(BAD_ARGUMENTS)
    if not isinstance(call_id, str) or not call_id:
        return ToolOutcome(NO_IDENTITY)
    if direct and (listed := _listed_directly(names, name, arguments)):
        return ToolOutcome(LISTED_DIRECTLY, content=listed)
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
                       call_id: Any, *, direct: bool = False) -> ToolOutcome:
    """One registry tool for native background work whose launching turn has ended (its session lease is valid).

    Registry dispatch only: through the same ``handle_function_call`` (hooks, approvals keyed by the lease's route)
    as a live turn, but with no transcript commit, no turn iteration budget and no agent-bound executor, since there
    is no live turn to own those. Tools that need one are refused (``NEEDS_LIVE_TURN``), not run; ``delegate_task`` is
    agent-bound but needs no turn. ``direct`` as for ``execute``."""
    name = authorized_name(agent, names, wire_name, direct=direct)
    if name is None:
        return ToolOutcome(NOT_ENABLED)
    if not isinstance(arguments, dict):
        return ToolOutcome(BAD_ARGUMENTS)
    if not isinstance(call_id, str) or not call_id:
        return ToolOutcome(NO_IDENTITY)
    if direct and (listed := _listed_directly(names, name, arguments)):
        return ToolOutcome(LISTED_DIRECTLY, content=listed)
    if name == "delegate_task":  # a controller's verb needs the agent, never a turn: it can dispatch from any turn
        from agent.display import _detect_tool_failure
        content = agent._dispatch_delegate_task(arguments)
        return ToolOutcome(content=content, failed=bool(_detect_tool_failure(name, content)[0]))
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS
    memory_manager = getattr(agent, "_memory_manager", None)
    if (name in INLINE_TOOL_EXECUTORS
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
