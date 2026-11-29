"""The host side of a runtime plugin: ``NativeRuntime`` and the ``NativeHost`` view its hooks receive.

A runtime plugin (``ctx.register_runtime_provider``) subclasses ``NativeRuntime`` and must leave every agent-taking
``AgentRuntime`` hook to it (``plugin_runtime_error``; the registrar refuses anything else). The host keeps calling
those hooks with its agent; ``NativeRuntime`` answers them by handing the plugin a ``NativeHost`` instead, so plugin
entry points never receive the agent. That is a contract, not a sandbox: plugin code is trusted in-process Python.
AIAgent backs these services. Each member exists because a shipped runtime plugin consumes it; this is not a general
agent facade, and it grows only with a consumer.

The plugin's session object (stored in the ``session_attr`` slot through ``NativeHost.session``) answers ``close()``,
``is_closed``, ``pending_work()``, ``request_interrupt()``, ``send(text, *, external=False)``, ``release(on_closed)`` and
``idle_seconds()``; the host's lifecycle paths (release, close, unload guard, interrupt, send) use only those, plus the
optional ``release_native`` primitive. A session that holds accepted text until a boundary of its
turn also answers ``undelivered_steers()``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import inspect
import logging
import threading
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

from agent.agent_runtime import AgentRuntime, Fate, Release, retired_view
from agent.runtime_host_helpers import _call_guarded
from agent.runtime_turn_result import TurnResult

logger = logging.getLogger(__name__)


class NativeRuntime(AgentRuntime):
    """Base of a runtime plugin. Implement ``run_native_turn`` and, for native manual compaction,
    ``compact_native``. ``retain_idle_session``: the session lives for the whole conversation (between turns an
    idle one is kept, not released); a runtime implementing ``release_native`` decides its between-turns release.
    ``billing``: ``"unknown"`` (the runtime bills under a login Hermes cannot see: usage is counted unpriced) or
    ``"estimated"`` (priced at the resolved route's rates). ``compaction_cooldown`` says which failures arm the shared
    cooldown of the host's compaction ladder (``_NativeCompaction``); its warnings name ``display_name`` and its
    telemetry classes are prefixed with ``compaction_label`` (default ``name``; set only where the shared-metrics
    closed set already pins another prefix). ``native_session_key``: the binding key naming the native session (its
    id), which lets the conversation's compaction count span runtime switches, the sessions the runtime replaces and
    compression continuations (``agent.native_compaction_total``); without one only the bound session counts.
    Every agent-taking ``AgentRuntime`` hook is the host's (``plugin_runtime_error``)."""
    retain_idle_session: bool = False
    native_session_key: str = ""
    billing: str = "unknown"
    compaction_label: str = ""
    # "automatic": only automatic attempts arm, on any failure (unavailable, abort, failed, no-op).
    # "failures": failed outcomes arm whether forced or not; an abort (raised) never does.
    compaction_cooldown: str = "automatic"
    # The runtime defers tool schemas itself (Claude Code's ToolSearch): ``NativeHost.tool_catalog`` lists every tool
    # the session reaches, the ones Tool Search keeps behind ``tool_call`` included, under its own name and schema, so
    # the runtime's own permission rules can name each one. Policy is unchanged (``agent.transports.dynamic_tools``).
    direct_tools: bool = False
    # With ``direct_tools``: the runtime cannot change its list once a session started (Codex's ``dynamicTools``). The
    # catalog then keeps the bridge for tools that arrive later, and defers the curated cold tools.
    fixed_tools: bool = False

    def run_native_turn(self, host: "NativeHost", *, user_message: Any, original_user_message: Any,
                        messages: list[dict[str, Any]], effective_task_id: str, should_review_memory: bool = False,
                        progress: Any = None) -> TurnResult:
        """One whole turn (``AgentRuntime.run_turn``'s contract), given the host view instead of the agent."""
        raise NotImplementedError(f"{self.name} does not own the turn")

    def compact_native(self, host: "NativeHost", messages: list, task_id: str) -> Optional[Callable[[], Any]]:
        """Prepare a native compaction of the runtime's own session (raising: the session is unavailable; None: there
        is no native session to compact, a skip) and return the operation the host runs inside its compaction status.
        The operation does the vendor call and its session and binding consequences, and returns the native outcome,
        read for ``error``, ``interrupted``, ``compacted`` and ``no_op_reason``. An outcome that carries
        ``compaction_usage`` (canonical buckets, None when the compaction reported none) asks the host to record the
        boundary from the compaction itself (with its ``thread_id``, ``turn_id``, ``context_window``) instead of
        awaiting the next turn's usage. ``context_tokens`` (optional int): the runtime's own count of the tokens in its
        context after the compaction, the figure /context shows until the next turn; None or absent when the runtime
        reports none (a usage bucket is never read as one). ``context_tokens_at_least`` (optional int): with no
        ``context_tokens``, a count of only part of that context, which /compress reports as a lower bound and which
        is never stored or shown as the size. Policy (when to attempt, cooldown, warnings, telemetry, commit) is the
        host's."""
        raise NotImplementedError

    def compaction_boundaries(self, host: "NativeHost") -> Optional[tuple[int, str]]:
        """``(count, provenance)``: compaction boundaries the runtime's OWN durable history of the bound native session
        records (automatic and manual alike, each once), or None when the runtime keeps none Hermes can read. Read-only:
        no session start, no model call, no binding write; the host may call it for a conversation the runtime does
        not serve now, with only ``session_id`` and ``binding_get`` to read."""
        return None

    def compaction_readback(self, host: "NativeHost") -> Any:
        """The auto-compaction settings the runtime itself reported for this conversation
        (``agent.auto_compaction.CompactionReadback``), or None when it reported none. Read-only: never starts or
        rolls a session just to answer."""
        return None

    def release_native(self, host: "NativeHost", *, finite: bool = False) -> bool:
        """Optional between-turns release of the runtime's own session (``host.session``), instead of the
        ``retain_idle_session`` policy: free what can be freed without ending owned work and return True while the
        session must stay attached (it still owns running work); False lets the host close it. ``finite``: a one-shot
        turn ended (as a process exit would end the session)."""
        raise NotImplementedError

    def run_turn(self, agent: Any, **turn: Any) -> TurnResult:
        if getattr(agent, "compression_checkpoint_required", False) is True:
            from agent.conversation_compression import _checkpoint_blocked
            raise _checkpoint_blocked(f"{self.name} compacts its own thread without a pre-compaction transcript boundary")
        return self.run_native_turn(NativeHost(agent, self), **turn)

    def close_session(self, agent: Any) -> None:
        session = self.session(agent)
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()
        setattr(agent, self.session_attr, None)

    def pending_work(self, agent: Any) -> tuple[str, ...]:
        session = self.session(agent)
        return session.pending_work() if session is not None and not session.is_closed else ()

    def release_after_turn(self, agent: Any, *, finite: bool = False) -> Release:
        session = self.session(agent)
        if session is None:
            return Release.NONE
        if type(self).release_native is not NativeRuntime.release_native:  # the runtime frees what it can itself
            if self.release_native(NativeHost(agent, self), finite=finite):
                return Release.PENDING
            self.close_session(agent)
            return Release.RELEASED
        if finite:
            return Release.RETAINED
        if session.is_closed or not (self.retain_idle_session or self.pending_work(agent)):
            self.close_session(agent)
            return Release.RELEASED
        return Release.PENDING if self.pending_work(agent) else Release.RETAINED

    def release(self, agent: Any, on_closed: Callable[[], None]) -> None:
        """The session owns the wait: it closes itself when its work ends, or stands down if a new turn starts on it."""
        self.session(agent).release(on_closed)

    def idle_seconds(self, agent: Any) -> float:
        session = self.session(agent)
        return session.idle_seconds() if session is not None else 0.0

    def send(self, agent: Any, text: str, *, external: bool = False, interrupt: bool = False) -> Fate:
        """The session owns the native protocol; with no live session, or a turn being stopped, nothing takes this. A
        session whose ``send`` has no ``interrupt`` takes a redirect as it takes any other message."""
        session = self.session(agent)
        if session is None or getattr(agent, "_interrupt_requested", False):
            return Fate.MISSED
        cut = {"interrupt": True} if interrupt and "interrupt" in inspect.signature(session.send).parameters else {}
        fate = session.send(text, external=external, **cut)
        if fate is not Fate.MISSED and not external:
            agent._turn_user_intervened = True
        return fate

    def native_auto_compaction(self, agent: Any) -> bool:
        from agent.auto_compaction import host_auto_enabled
        return not host_auto_enabled(agent)

    @property
    def supports_manual_compaction(self) -> bool:
        return type(self).compact_native is not NativeRuntime.compact_native

    def compact(self, agent: Any, **kw: Any) -> Optional[tuple]:
        if not self.supports_manual_compaction:
            return None
        compaction = _NativeCompaction(agent, self, **kw)
        compaction.run()
        return compaction.unchanged()


def native_compaction_boundaries(agent: Any) -> Optional[tuple[int, str]]:
    """``(count, provenance)`` of the compactions native runtimes durably recorded for the agent's conversation, every
    native session it has bound counted once (``agent.native_compaction_total``), or None for ordinary Hermes or when
    no runtime keeps a count. May read files: call off the event loop."""
    from agent.agent_runtime import get_runtime_for_agent
    from agent.native_compaction_total import conversation_compactions
    runtime = get_runtime_for_agent(agent)
    if not isinstance(runtime, NativeRuntime):
        return None
    return conversation_compactions(agent, runtime)


class _ReadOnlyBindings:
    """A session store that answers binding reads only: a status read can never patch a native binding."""
    __slots__ = ("sessions", "lineage")

    def __init__(self, db: Any) -> None:
        self.sessions = SimpleNamespace(get_model_config_value=db.sessions.get_model_config_value)
        self.lineage = SimpleNamespace(lineage=db.lineage.lineage)


class _StatusSubject:
    """A conversation with no resident agent as the read-only status hooks (``compaction_boundaries``,
    ``compaction_readback``) see it through ``NativeHost``: its resolved route, bound session and configured policy,
    no native session, no tools, and bindings it can only read."""

    def __init__(self, route: dict, *, model: str, session_id: str, session_db: Any, policy: Any) -> None:
        self.api_mode = str(route.get("api_mode") or "")
        self.provider = str(route.get("provider") or "")
        self.requested_provider = str(route.get("requested_provider") or "")
        self.base_url = str(route.get("base_url") or "")
        self.model, self.session_id, self.auto_compaction_policy = model, session_id, policy
        self._session_db = _ReadOnlyBindings(session_db) if session_db is not None else None


def native_status_subject(route: dict, *, model: str, session_id: str, session_db: Any, policy: Any) -> Any:
    """What ``agent.auto_compaction.status_line`` and ``native_compaction_boundaries`` read for a native-runtime
    conversation that has no resident agent (between restarts, after cache eviction), or None when the resolved
    ``route`` is not a native runtime. Building it starts nothing and writes nothing."""
    from agent.agent_runtime import get_runtime
    if not isinstance(get_runtime(str(route.get("api_mode") or "")), NativeRuntime) or not session_id:
        return None
    return _StatusSubject(route, model=model, session_id=session_id, session_db=session_db, policy=policy)


# The ``AgentRuntime`` hooks the host calls with its agent. ``NativeRuntime`` answers them through the session protocol
# and ``NativeHost`` views; a plugin override of one would hand plugin code the raw agent.
_AGENT_HOOKS = tuple(sorted(name for name, member in vars(AgentRuntime).items()
                            if callable(member) and "agent" in inspect.signature(member).parameters))


def plugin_runtime_error(runtime: Any) -> Optional[str]:
    """Why ``runtime`` is not a supported plugin runtime, or None. A plugin runtime is a ``NativeRuntime`` that leaves
    every agent-taking hook to the host, so its entry points receive views. This keeps the raw agent out of the
    supported contract; it is not isolation (plugin code runs in-process and trusted)."""
    if not isinstance(runtime, NativeRuntime):
        return (f"runtime {getattr(runtime, 'name', runtime)!r} must subclass agent.native_runtime_host.NativeRuntime "
                "(plugin runtimes receive a NativeHost view, never the agent)")
    raw = [name for name in _AGENT_HOOKS
           if name in vars(runtime) or getattr(type(runtime), name) is not getattr(NativeRuntime, name)]
    if raw:
        return (f"runtime {runtime.name!r} overrides host-owned agent hooks {', '.join(raw)}; implement "
                "run_native_turn/compact_native and the session protocol instead")
    return None


_RAISE = object()  # ``NativeHost._fenced``: a stale call raises instead of returning a value


class NativeHost:
    """What a runtime plugin may use of the conversation it serves: route data, its own session slot and state, and
    the host's tool, binding, persistence, accounting, interrupt, activity, approval and delivery services."""
    __slots__ = ("_served", "_runtime")

    def __init__(self, agent: Any, runtime: AgentRuntime) -> None:
        self._served, self._runtime = agent, runtime

    @property
    def _agent(self) -> Any:
        """The conversation this view serves. A view whose generation a plugin reload retired and whose session was
        closed (the conversation moved to the replacement) fails closed: late callbacks of that session never reach
        it."""
        if retired_view(self._served, self._runtime):
            from hermes_cli.runtime_provider import RuntimeSelectionError
            raise RuntimeSelectionError(f"runtime {self._runtime.name!r} was unloaded or replaced (plugin reload); "
                                        "this view of its closed session no longer serves the conversation")
        return self._served

    def _fenced(self, service: Optional[Callable[..., Any]], stale: Any) -> Optional[Callable[..., Any]]:
        """``service`` bound to this view's generation: a session keeps host callables it captured at open, so once a
        reload retired the generation and the conversation moved on, a later call returns ``stale`` (or, for
        ``_RAISE``, raises the view's error) and never reaches the conversation."""
        if service is None:
            return None

        def fenced(*args: Any, **kwargs: Any) -> Any:
            if retired_view(self._served, self._runtime):
                return self._agent if stale is _RAISE else stale  # ``self._agent`` raises for a stale view
            return service(*args, **kwargs)
        return fenced

    # -- route and session data (read-only) ---------------------------------------------------------------------
    @property
    def session_id(self) -> Optional[str]:
        return getattr(self._agent, "session_id", None)

    @property
    def model(self) -> str:
        return str(getattr(self._agent, "model", "") or "")

    @property
    def base_url(self) -> str:
        return str(getattr(self._agent, "base_url", "") or "")

    @property
    def provider(self) -> str:
        """The resolved provider (a label of Hermes' route; the runtime authenticates by its own login)."""
        return str(getattr(self._agent, "provider", "") or "")

    @property
    def forwarded_route(self) -> Optional[dict]:
        """Where this runtime is pointed when the route is a REAL provider's instead of the runtime's own: ``{provider,
        base_url, api_key, wire_api_mode, credential_kind}`` exactly as Hermes resolved them (config, env or pool, as the
        ordinary loop would), or None when the runtime uses its own login (its own provider) or cannot be pointed at an
        endpoint. The credential is for injection into the runtime's launch only; never store, log or echo it."""
        from hermes_cli.runtime_provider import forwarded_route
        return forwarded_route(self._agent, self._runtime)

    @property
    def requested_provider(self) -> str:
        """The provider name the user selected before resolution (``providers.<name>`` for a named custom one)."""
        return str(getattr(self._agent, "requested_provider", "") or "")

    @property
    def request_overrides(self) -> dict:
        """This turn's effective request overrides (``/fast`` service tier windows included)."""
        from agent.fast_mode import effective_request_overrides
        return effective_request_overrides(self._agent)

    @property
    def reasoning_config(self) -> Any:
        return getattr(self._agent, "reasoning_config", None)

    @property
    def cwd(self) -> str:
        from agent.runtime_cwd import resolve_agent_cwd
        return getattr(self._agent, "session_cwd", None) or str(resolve_agent_cwd())

    @property
    def developer_prompt(self) -> str:
        """The system prompt composition the ordinary loop sends (cached prompt plus the ephemeral one)."""
        from agent.runtime_host_helpers import _native_developer_instructions
        return _native_developer_instructions(self._agent)

    @property
    def compaction_policy(self) -> Any:
        from agent.auto_compaction import policy_for
        return policy_for(self._agent)

    @property
    def config(self) -> dict:
        from hermes_cli.config import load_config
        return load_config()

    # -- this runtime's own session and state -------------------------------------------------------------------
    @property
    def session(self) -> Any:
        return getattr(self._agent, self._runtime.session_attr, None)

    @session.setter
    def session(self, value: Any) -> None:
        setattr(self._agent, self._runtime.session_attr, value)

    def state(self, factory: Callable[[], Any]) -> Any:
        """This runtime generation's private per-conversation state (created by ``factory`` on first use; a
        replacement generation starts its own)."""
        states = vars(self._agent).setdefault("_native_runtime_state", {})
        generation, current = states.get(self._runtime.name, (None, None))
        if generation is not self._runtime or not isinstance(current, factory):
            current = factory()
            states[self._runtime.name] = (self._runtime, current)
        return current

    # -- host tools ---------------------------------------------------------------------------------------------
    def tool_catalog(self, *, direct: Optional[bool] = None,
                     defer: bool = True) -> tuple[list[dict], dict[str, str], str]:
        """(wire schemas, wire name -> Hermes name, fingerprint) of the tools this session authorizes. ``direct=False``:
        the ordinary catalog, whatever the runtime opted into (a thread that predates it). ``defer=False``: a fixed
        catalog with nothing deferred, for a route that could not find a deferred tool again."""
        from agent.transports.dynamic_tools import tool_catalog
        direct = self._direct if direct is None else direct
        return tool_catalog(self._agent, direct=direct, defer=defer,
                            fixed=direct and bool(getattr(self._runtime, "fixed_tools", False)))

    @property
    def _direct(self) -> bool:
        return bool(getattr(self._runtime, "direct_tools", False))

    def execute_tool(self, names: dict[str, str], messages: list[dict], task_id: str, wire_name: Any,
                     arguments: Any, call_id: Any, projected: list[dict], *,
                     before_dispatch: Optional[Callable[[], None]] = None,
                     open_call: Optional[Callable[[], Any]] = None) -> Any:
        """One live-turn call through Hermes policy, budget, approval and persistence (``ToolOutcome``).
        ``before_dispatch`` runs once the call is enabled and well-formed; ``open_call`` returns the runtime's own
        assistant row opening the call (``agent.transports.dynamic_tools.execute``)."""
        from agent.transports.dynamic_tools import execute
        return execute(self._agent, names, messages, task_id, wire_name, arguments, call_id, projected=projected,
                       before_dispatch=before_dispatch, open_call=open_call, direct=self._direct)

    def tool_retry_safe(self, names: dict[str, str], wire_name: Any) -> bool:
        """The session still authorizes ``wire_name`` and its registry entry is safe to re-run after a lost reply."""
        from agent.transports.dynamic_tools import authorized_name
        from tools.registry import registry
        name = authorized_name(self._agent, names, wire_name, direct=self._direct)
        entry = registry.get_entry(name) if name else None
        return entry is not None and entry.retry_safe

    def execute_background_tool(self, names: dict[str, str], task_id: str, wire_name: Any, arguments: Any,
                                call_id: Any) -> Any:
        """One registry call for native work whose launching turn ended (``ToolOutcome``; no transcript commit)."""
        from agent.transports.dynamic_tools import execute_background
        return execute_background(self._agent, names, task_id, wire_name, arguments, call_id, direct=self._direct)

    def history_seed(self, messages: list[dict], names: dict[str, str]) -> Any:
        """The transcript seed (``HistorySeed``: ``text``, ``omitted_before``) for a fresh native session."""
        from agent.runtime_history_seed import build_history_seed
        return build_history_seed(messages, self._agent, names)

    def prior_context(self, messages: list[dict]) -> Any:
        """The newest working context another runtime holds for this conversation (``ContextExport``), for a fresh
        native session to seed from with its own budget (``agent.runtime_context.render_context``). None when the
        Hermes transcript is itself the newest working context (seed with ``history_seed``) or no export could be
        built (logged; the caller falls back to ``history_seed``). The source runs as admitted work and changes
        nothing; ``messages`` ends with the turn being submitted."""
        from agent.runtime_context import build_source, choose_runtime, export_source
        db = self._db()
        if db is None:
            return None
        current = messages[-1] if messages and messages[-1].get("role") == "user" else None
        try:
            source = build_source(db, self.session_id, current)
            runtime = choose_runtime(source)
        except Exception:
            logger.debug("prior context: no source view of session %s", self.session_id, exc_info=True)
            return None
        if not runtime.api_mode:
            return None
        try:
            return export_source(source, runtime)
        except Exception:
            logger.warning("%s context export for session %s failed; seeding from the Hermes transcript",
                           runtime.name, self.session_id, exc_info=True)
            return None

    def recall_tool(self, names: dict[str, str]) -> Optional[str]:
        """Wire name of ``session_search`` when the host selected it for this session, else None."""
        from agent.runtime_history_seed import recall_wire_name
        return recall_wire_name(self._agent, names)

    # -- the durable native binding (this session row's model_config) -------------------------------------------
    def _db(self) -> Any:
        from agent.runtime_host_helpers import agent_store
        return agent_store(self._agent) if self.session_id else None

    def binding_get(self, key: str) -> Any:
        db = self._db()
        return db.sessions.get_model_config_value(self.session_id, key) if db is not None else None

    def binding_patch(self, values: dict[str, Any]) -> None:
        db = self._db()
        if db is not None:
            from agent.native_compaction_total import with_retired_native_session
            _call_guarded(db.sessions.patch_model_config, "%s binding persistence failed", self._runtime.name,
                          args=(self.session_id, with_retired_native_session(self, db, values)))

    def transcript_head(self) -> Optional[int]:
        from agent.runtime_history_seed import transcript_head
        db = self._db()
        return transcript_head(db, self.session_id) if db is not None else None

    def observed_since(self, checkpoint: Any) -> list[dict[str, Any]]:
        """What was said outside any turn since the bound native session's ``checkpoint`` (a call's spoken lines: the
        caller's as ``user``, the voice's as ``assistant``), oldest first. The runtime delivers them through its own
        native channels before the turn it is starting; they never wake the session on their own."""
        from agent.runtime_history_seed import observed_after
        db = self._db()
        return observed_after(db, self.session_id, checkpoint) if db is not None else []

    def binding_is_stale(self, checkpoint: Any, refused: Any = None) -> bool:
        """The transcript moved past ``checkpoint`` without the bound native session (rows through ``refused``, a
        turn the native session refused without side effects, do not count)."""
        from agent.runtime_history_seed import binding_is_stale
        db = self._db()
        return db is not None and binding_is_stale(db, self.session_id, checkpoint, refused)

    def omitted_floor(self, record: Any, native_id: Optional[str]) -> Optional[int]:
        from agent.runtime_history_seed import restored_omitted_floor
        return restored_omitted_floor(record, native_id, self.session_id)

    def omitted_record(self, native_id: Optional[str], floor: Optional[int],
                       through: Optional[int] = None) -> Optional[dict]:
        from agent.runtime_history_seed import omitted_history_record
        return omitted_history_record(native_id, floor, self.session_id, through)

    def seed_through(self) -> Optional[int]:
        """The newest Hermes row a seed built now carries: a fresh native session seeded now holds the rows through it
        only through its seed (recorded with its binding, ``omitted_record(through=)``)."""
        from agent.runtime_history_seed import seed_through
        db = self._db()
        return seed_through(db, self.session_id) if db is not None else None

    def seeded_through(self, record: Any, native_id: Optional[str]) -> Optional[int]:
        """The seed boundary the binding recorded for exactly ``native_id`` (None: none recorded)."""
        from agent.runtime_history_seed import restored_seed_through
        return restored_seed_through(record, native_id, self.session_id)

    # -- turn services ------------------------------------------------------------------------------------------
    def persist(self, native: Any, messages: list[dict]) -> bool:
        """Splice ``native.projected_messages`` into ``messages`` and flush; True when durable."""
        from agent.runtime_host_helpers import _persist_projected_messages
        return _persist_projected_messages(self._agent, native, messages)

    def consume_interrupt(self, active: bool = True) -> tuple[bool, Any]:
        from agent.runtime_host_helpers import _consume_user_interrupt
        return _consume_user_interrupt(self._agent, active)

    def record_usage(self, usage: Optional[dict[str, Any]], messages: list[dict], *,
                     context_window: Optional[int] = None, last_prompt_tokens: Optional[int] = None) -> dict[str, Any]:
        """Count one native call's canonical token buckets (``input_tokens``, ``output_tokens``,
        ``cache_read_tokens``, ``cache_write_tokens``, optional ``reasoning_tokens``/``total_tokens``/``raw``; None
        when the runtime reported none). With ``billing == "unknown"`` it is WITHOUT a cost: the runtime bills under
        its own login, which Hermes cannot see; provider and base URL stay labels of the route Hermes resolved, and a
        usage-less call after a native compaction arms the cooldown. With ``"estimated"`` the call is priced at the
        resolved route's rates (``_record_estimated_usage``) and ``context_window`` updates the compressor.
        ``last_prompt_tokens``: when ``usage`` sums a whole native tool loop (several model requests), the prompt size
        of its LAST request. The context figure (compressor, usage anchor, the returned ``last_prompt_tokens``) is that
        request's, while the session counters keep the sum: a turn's lifetime tokens are not its current context."""
        if self._runtime.billing == "estimated":
            return _record_estimated_usage(self._agent, self._runtime.name, usage, messages, context_window,
                                           last_prompt_tokens=last_prompt_tokens)
        from agent.runtime_host_helpers import _coerce_usage_int, _queue_token_counts
        from agent.usage_anchor import capture_usage_anchor, set_usage_anchor
        agent = self._agent
        agent.session_api_calls += 1
        usage = usage or {}
        buckets = {key: _coerce_usage_int(usage.get(key))
                   for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")}
        prompt_tokens = buckets["input_tokens"] + buckets["cache_read_tokens"] + buckets["cache_write_tokens"]
        fields = {**buckets, "reasoning_tokens": 0, "prompt_tokens": prompt_tokens,
                  "completion_tokens": buckets["output_tokens"], "total_tokens": prompt_tokens + buckets["output_tokens"]}
        for key, value in fields.items():
            setattr(agent, f"session_{key}", getattr(agent, f"session_{key}", 0) + value)
        context = _context_fields(fields, last_prompt_tokens)
        prompt_tokens = context["prompt_tokens"]
        compressor = getattr(agent, "context_compressor", None)
        if compressor is not None and usage:
            with contextlib.suppress(Exception):
                compressor.update_from_response(context)
            agent._native_compaction_awaiting_usage = False
        elif (compressor is not None and getattr(agent, "_native_compaction_awaiting_usage", False)
              and getattr(compressor, "awaiting_real_usage_after_compression", False)):
            _usage_less_after_compaction(agent, compressor)
        if usage:
            anchor = capture_usage_anchor(prompt_tokens, buckets["output_tokens"], messages)
            if anchor is not None:
                set_usage_anchor(agent, anchor)
        _queue_token_counts(agent, f"{self._runtime.name} token persistence failed (session=%s): %s",
                            counts=lambda: dict(model=agent.model, billing_provider=agent.provider,
                                                billing_base_url=agent.base_url, api_call_count=1,
                                                **{k: fields[k] for k in (*buckets, "reasoning_tokens")},
                                                billing_mode="unknown"))
        return {**fields, "last_prompt_tokens": prompt_tokens}

    def after_turn(self, *, tool_iterations: int, final_text: str, completed: bool, interrupted: bool,
                   original_user_message: Any, messages: list[dict], review_memory: bool,
                   review_skills: bool = False) -> None:
        """The host's post-turn work: skill-nudge counting, external memory sync for a completed turn, and the
        background review. Skill review only for ``review_skills`` (a runtime whose tool loop runs Hermes tools,
        ``skill_manage`` included) once the nudge interval tripped, as the ordinary loop counts it."""
        agent = self._agent
        from agent.runtime_host_helpers import native_output_text
        final_text = native_output_text(agent, final_text)
        agent._iters_since_skill = getattr(agent, "_iters_since_skill", 0) + tool_iterations
        skills = bool(review_skills and 0 < agent._skill_nudge_interval <= agent._iters_since_skill
                      and "skill_manage" in agent.valid_tool_names)
        if skills:
            agent._iters_since_skill = 0
        if completed:
            _call_guarded(getattr(agent, "_sync_external_memory_for_turn", None), "native memory sync failed",
                          kwargs=dict(original_user_message=original_user_message, final_response=final_text,
                                      interrupted=False, messages=messages))
        if final_text and not interrupted and (review_memory or skills):
            _call_guarded(getattr(agent, "_spawn_background_review", None), "native background review failed",
                          kwargs=dict(messages_snapshot=list(messages), review_memory=review_memory,
                                      review_skills=skills))

    def record_compaction(self, *, thread_id: Any, turn_id: Any, has_usage: bool, forced: bool = False,
                          approx_tokens: Optional[int] = None) -> None:
        """Record a compaction boundary the runtime's own session went through (observed mid-turn, or ``forced`` by
        a host request): the native session owns the compacted context, so local transcript rows are NOT rewritten,
        only the compaction counters, the usage anchor and the ``session:compress`` event. Without ``has_usage`` the
        next real usage is awaited before the estimate is trusted again."""
        _record_native_compaction(self._agent, self._runtime.name, thread_id=thread_id, turn_id=turn_id,
                                  has_usage=has_usage, forced=forced, approx_tokens=approx_tokens)

    def warn(self, text: str) -> None:
        """A user-visible warning on this conversation's surface."""
        with contextlib.suppress(Exception):
            self._agent._emit_warning(text)

    def notice(self, text: str) -> None:
        """A one-time status-rail notice on this conversation's surface (not a warning)."""
        self._agent._emit_diagnostic_status(text)

    def touch(self, what: str) -> None:
        """Activity heartbeat (keeps the gateway's inactivity watchdog from firing)."""
        _call_guarded(getattr(self._agent, "_touch_activity", None), "native activity callback failed", args=(what,))

    @contextlib.contextmanager
    def activity_scope(self) -> Iterator[None]:
        """Bind the heartbeat as this thread's activity callback (approval waits heartbeat through it)."""
        from terminal_backends.environment import get_activity_callback, set_activity_callback
        prior = get_activity_callback()
        set_activity_callback(self._agent._touch_activity)
        try:
            yield
        finally:
            set_activity_callback(prior)

    def approval_callback(self) -> Optional[Callable[..., str]]:
        """The attended approval surface for native permission asks, or None (fail closed)."""
        from agent.transports.native_approval import resolve_approval_callback
        try:
            callback = resolve_approval_callback()
        except Exception:
            return None
        return self._fenced(callback, "unavailable")  # declined as no approval surface, not the user's refusal

    def approval_bypass(self) -> bool:
        """The user explicitly bypassed approvals for this session (``/yolo``)."""
        try:
            from approval.gate import is_approval_bypass_active
            return bool(is_approval_bypass_active())
        except Exception:
            return False

    @property
    def publish_background(self) -> Optional[Callable[[dict], Optional[bool]]]:
        """This turn's session-scoped ``background.complete`` delivery (None where the surface has none). It returns
        whether the event was published, None once that session ended."""
        return self._fenced(getattr(self._agent, "_native_background_publish", None), None)

    @property
    def background_lease_factory(self) -> Optional[Callable[[], Any]]:
        """Opens a session lease for native work that outlives this turn (None where the surface offers none)."""
        return self._fenced(getattr(self._agent, "_native_background_lease_factory", None), _RAISE)


def _usage_less_after_compaction(agent: Any, compressor: Any) -> None:
    """The native /compact did not price the next prompt and that prompt omitted usage too: consume the latch and
    defer identical automatic retries through the shared cooldown rather than compacting every turn."""
    with contextlib.suppress(Exception):
        compressor.update_from_response({})
    note_usage_less = getattr(compressor, "note_usage_less_response", None)
    if callable(note_usage_less):
        with contextlib.suppress(Exception):
            note_usage_less()
    agent._native_compaction_awaiting_usage = False
    try:
        from agent.context_compressor import _SUMMARY_FAILURE_COOLDOWN_SECONDS
        compressor._record_compression_failure_cooldown(
            _SUMMARY_FAILURE_COOLDOWN_SECONDS, "native compaction could not be verified: next turn omitted usage")
    except Exception:
        logger.debug("native-compaction usage cooldown could not be recorded", exc_info=True)


def _context_fields(fields: dict[str, Any], last_prompt_tokens: Any) -> dict[str, Any]:
    """The usage fields the context figure reads: ``fields`` itself, or with a runtime-reported ``last_prompt_tokens``
    (its last request's prompt size, when ``fields`` sum several requests) as the prompt."""
    last = _positive_int(last_prompt_tokens)
    if last is None:
        return fields
    return {**fields, "prompt_tokens": last, "total_tokens": last + fields.get("completion_tokens", 0)}


def _record_estimated_usage(agent: Any, label: str, usage: Optional[dict[str, Any]], messages: Any,
                            context_window: Optional[int], *, last_prompt_tokens: Optional[int] = None) -> dict[str, Any]:
    """``NativeHost.record_usage`` for a runtime whose usage is priced at the resolved route's rates: canonical buckets
    (``input_tokens`` uncached) priced with ``estimate_usage_cost`` and counted on the session; a call with no usage
    still counts as one API call. ``messages`` (the transcript mirror) lets real usage anchor the next preflight: the
    runtime bypasses the main loop's capture and its mirror is never compacted natively, so without an anchor the rough
    estimate grows monotonically and hermes-mode fires native compaction on tiny sessions (#100381)."""
    from agent.runtime_host_helpers import _queue_token_counts
    agent.session_api_calls += 1
    compressor = getattr(agent, "context_compressor", None)

    def billing(**extra):
        return dict(model=agent.model, billing_provider=agent.provider, billing_base_url=agent.base_url, api_call_count=1, **extra)
    if not usage:
        if compressor is not None and getattr(compressor, "awaiting_real_usage_after_compression", False):
            # No usage cannot adjudicate the pending compaction; unlatch preflight deferral.
            compressor.update_from_response({})
        if compressor is not None and callable(getattr(compressor, "note_usage_less_response", None)):
            compressor.note_usage_less_response()
        _queue_token_counts(agent, f"{label} api-call persistence failed (session=%s): %s",
                            counts=lambda: billing(billing_mode="subscription_included"))
        return {}
    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost
    canonical_usage = CanonicalUsage(
        input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=usage.get("cache_read_tokens", 0), cache_write_tokens=usage.get("cache_write_tokens", 0),
        reasoning_tokens=usage.get("reasoning_tokens", 0), raw_usage=usage.get("raw"),
    )
    prompt_tokens = canonical_usage.prompt_tokens
    total_tokens = usage.get("total_tokens") or canonical_usage.total_tokens
    token_counts = {f: getattr(canonical_usage, f) for f in
                    ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")}
    usage_dict = {"prompt_tokens": prompt_tokens, "completion_tokens": canonical_usage.output_tokens,
                  "total_tokens": total_tokens, **token_counts}
    context = _context_fields(usage_dict, last_prompt_tokens)
    if compressor is not None:
        try:
            compressor.update_from_response(context)
            if isinstance(context_window, int) and context_window > 0:
                compressor.context_length = context_window
                from agent.context_default_record import confirm_context_length
                # The runtime reported this window for the turn's route: an idle read may keep it.
                confirm_context_length(context_window, getattr(compressor, "model", ""), getattr(compressor, "base_url", ""))
        except Exception:
            logger.debug("%s usage update failed", label, exc_info=True)
    if isinstance(messages, list):
        from agent.usage_anchor import capture_usage_anchor, set_usage_anchor
        anchor = capture_usage_anchor(context["prompt_tokens"], canonical_usage.output_tokens, messages)
        if anchor is not None:
            set_usage_anchor(agent, anchor)
    for key, value in usage_dict.items():
        setattr(agent, f"session_{key}", getattr(agent, f"session_{key}") + value)
    cost_result = estimate_usage_cost(
        agent.model, canonical_usage, provider=agent.provider, base_url=agent.base_url, api_key=getattr(agent, "api_key", ""),
    )
    cost_usd = float(cost_result.amount_usd) if cost_result.amount_usd is not None else None
    if cost_usd is not None:
        agent.session_estimated_cost_usd += cost_usd
    agent.session_cost_status, agent.session_cost_source = cost_result.status, cost_result.source
    cost_fields = {"estimated_cost_usd": cost_usd, "cost_status": cost_result.status, "cost_source": cost_result.source}
    _queue_token_counts(
        agent, f"{label} token persistence failed (session=%s, tokens=%d): %s", total_tokens,
        counts=lambda: billing(**token_counts, **cost_fields,
                               billing_mode="subscription_included" if cost_result.status == "included" else None),
    )
    return {**usage_dict, "last_prompt_tokens": context["prompt_tokens"], **cost_fields}


def _record_native_compaction(agent: Any, route: str, *, thread_id: Any, turn_id: Any, has_usage: bool, forced: bool,
                              approx_tokens: Optional[int]) -> None:
    """``NativeHost.record_compaction``. A compaction the runtime ran alone (not ``forced``) also shows the compaction
    status and is published as a provider-native compaction; a forced one is recorded by its compress_context attempt."""
    thread_id, turn_id = thread_id or "", turn_id or ""
    logger.info("%s compaction observed: session=%s thread=%s turn=%s force=%s",
                route, getattr(agent, "session_id", None) or "none", thread_id, turn_id, forced)
    if not forced:
        with contextlib.suppress(Exception):
            from agent.conversation_compression import COMPACTION_STATUS
            agent._emit_status(COMPACTION_STATUS)
    compressor = getattr(agent, "context_compressor", None)
    if compressor is not None:
        compressor.compression_count = getattr(compressor, "compression_count", 0) + 1
        compressor.last_compression_rough_tokens = approx_tokens or 0
        # The runtime owns this summary: a prior Hermes deterministic-fallback flag must not leak into it.
        record_boundary = getattr(type(compressor), "record_completed_compaction", None)
        if callable(record_boundary):
            record_boundary(compressor, used_fallback=False)
        elif hasattr(compressor, "_verify_compaction_cleared_threshold"):
            compressor._verify_compaction_cleared_threshold = True
        if not has_usage:
            compressor.last_prompt_tokens, compressor.last_completion_tokens = -1, 0
            compressor.awaiting_real_usage_after_compression = True
    # Native context was rewritten; the usage anchor's transcript snapshot no longer matches.
    from agent.usage_anchor import set_usage_anchor
    set_usage_anchor(agent, None)
    agent._last_compaction_in_place = False
    _call_guarded(getattr(agent, "event_callback", None) or None, f"event_callback error on {route} session:compress",
                  args=("session:compress", {
                      "platform": getattr(agent, "platform", None) or "", "session_id": getattr(agent, "session_id", None) or "",
                      "old_session_id": "", "in_place": False,
                      "compression_count": getattr(compressor, "compression_count", 0) if compressor is not None else 0,
                      "runtime": route, "thread_id": thread_id, "turn_id": turn_id,
                  }))
    if not forced:
        from agent.compaction_events import publish_provider_native
        publish_provider_native(agent)


def _positive_int(value: Any) -> Optional[int]:
    return value if type(value) is int and value > 0 else None


@dataclasses.dataclass(frozen=True)
class NativeCompactionOutcome:
    """What one native compaction attempt did: ``status`` is the attempt's telemetry status (``committed`` only after
    the runtime confirmed a compaction), ``failure_class`` its class, ``detail`` the runtime's own reason,
    ``context_tokens`` the context size the runtime reported after a committed compaction (None: not reported),
    ``context_tokens_at_least`` a lower bound on it when the runtime could not report the size itself."""
    status: str
    failure_class: Optional[str] = None
    detail: Optional[str] = None
    context_tokens: Optional[int] = None
    context_tokens_at_least: Optional[int] = None


class ManualNativeCompaction:
    """The caller's side of one manual native compaction (``compact_native_now``): the caller reports its outcome
    itself, so the host emits no warning of its own, and may stop it from another thread (``stop``): before the
    native call starts nothing is attempted; once it runs the stop reaches the runtime's operation
    (``request_interrupt`` on the callable ``compact_native`` returned, when it offers one)."""
    __slots__ = ("_lock", "_interrupt", "stopped")

    def __init__(self) -> None:
        self._lock, self._interrupt, self.stopped = threading.Lock(), None, False

    def stop(self) -> None:
        with self._lock:
            self.stopped, interrupt = True, self._interrupt
        if interrupt is not None:
            interrupt()

    def bind(self, interrupt: Optional[Callable[[], None]]) -> None:
        """Route stops to the running operation (``None``: unbind); a stop that arrived meanwhile reaches it now."""
        with self._lock:
            self._interrupt, stopped = interrupt, self.stopped
        if stopped and interrupt is not None:
            interrupt()


class _NativeCompaction:
    """One ``compress_context`` request for a plugin runtime that owns its session (host-internal; the plugin sees
    only ``compact_native``). The host decides whether to attempt, keeps the cooldown, status, warnings, telemetry and
    commit bookkeeping; the runtime's operation compacts its own session. Hermes writes no summary and keeps its mirror.
    Automatic attempts honour ``compression.auto`` (the runtime's own auto-compaction otherwise) and the failure
    cooldown, and only they arm the cooldown when the native attempt fails."""
    __slots__ = ("_agent", "_runtime", "messages", "task_id", "force", "_system_message", "_approx_tokens",
                 "_started_at", "_seed", "_heartbeat")

    def __init__(self, agent: Any, runtime: NativeRuntime, *, messages: list, system_message: Optional[str],
                 approx_tokens: Optional[int] = None, task_id: str = "default", force: bool = False,
                 started_at: float, attempt_seed: dict[str, Any]) -> None:
        self._agent, self._runtime = agent, runtime
        self.messages, self.task_id, self.force = messages, task_id, force
        self._system_message, self._approx_tokens = system_message, approx_tokens
        self._started_at, self._seed, self._heartbeat = started_at, attempt_seed, None

    def gate(self, label: str) -> Optional[tuple[str, str]]:
        """Why an automatic attempt does not run (the runtime's own auto-compaction, or the failure cooldown)."""
        from agent.auto_compaction import policy_for
        if self.force:
            return None
        mode = policy_for(self._agent).mode
        if mode != "hermes":
            return "skipped", f"{label}_auto_{mode}"
        return ("blocked", "blocked:cooldown") if self.cooldown_remaining() > 0 else None

    def run(self) -> None:
        runtime = self._runtime
        label = runtime.compaction_label or runtime.name
        shown = runtime.display_name or runtime.name
        skipped = self.gate(label)
        if skipped is not None:
            return self.record(*skipped)
        manual = self.manual()
        if manual is not None and manual.stopped:  # stopped before it started: no native call
            return self.record("aborted", "commit_fence_cancelled")
        try:  # the runtime ensures its session exactly as a turn would
            operation = runtime.compact_native(NativeHost(self._agent, runtime), self.messages, self.task_id)
        except Exception as exc:  # unavailable: report, never substitute a Hermes summary
            logger.warning("%s compaction unavailable", shown, exc_info=True)
            return self.failed(f"⚠ {shown} compaction unavailable: {exc}", str(exc), f"{label}_session_unavailable")
        if operation is None:  # no native session to compact
            return self.record("skipped", f"{label}_no_thread")
        self.begin()
        if manual is not None:
            manual.bind(getattr(operation, "request_interrupt", None))
        try:
            outcome = operation()
        except BaseException as exc:
            self.end(False)
            if runtime.compaction_cooldown == "automatic":
                self.arm(str(exc))
            self.record("aborted", f"exception:{type(exc).__name__}")
            raise
        finally:
            if manual is not None:
                manual.bind(None)
        error, interrupted, compacted = outcome.error, outcome.interrupted, bool(outcome.compacted)
        self.end(compacted and error is None and not interrupted)
        if error is not None or interrupted:
            self.failed(f"⚠ {shown} compaction failed: {error or 'interrupted'}",
                        str(error or "compaction interrupted"), f"{label}_compaction_failed")
        elif not compacted:
            reason = outcome.no_op_reason or "no compaction reported"
            self.failed(f"{shown} did not compact: {reason}", str(reason), f"{label}_compaction_noop", "skipped")
        else:
            self.committed(outcome)

    def manual(self) -> Optional[ManualNativeCompaction]:
        manual = getattr(self._agent, "_manual_native_compaction", None) if self.force else None
        return manual if isinstance(manual, ManualNativeCompaction) else None

    def failed(self, warning: str, error: str, failure_class: str, status: str = "failed") -> None:
        self._agent._native_compaction_detail = error
        if self.manual() is None:  # a manual caller reports the outcome itself: one message, not two
            with contextlib.suppress(Exception):
                self._agent._emit_warning(warning)
        if self._runtime.compaction_cooldown == "failures" and status == "failed":
            self.record_failure(error)
        else:
            self.arm(error)
        self.record(status, failure_class)

    def arm(self, error: str) -> None:
        if not self.force and self._runtime.compaction_cooldown == "automatic":
            self.record_failure(error)

    def unchanged(self) -> tuple[list, str]:
        from agent.conversation_compression import _existing_system_prompt
        return self.messages, _existing_system_prompt(self._agent, self._system_message)

    def record(self, status: str, failure_class: Optional[str], method: str = "none",
               context_tokens: Optional[int] = None, context_tokens_at_least: Optional[int] = None) -> None:
        """This attempt's telemetry (committed / aborted / failed / skipped / blocked), also kept on the agent as the
        outcome a manual caller reports (``native_compaction_outcome``)."""
        from agent.conversation_compression_telemetry import _emit_bypassed_attempt_telemetry
        self._agent._native_compaction_outcome = NativeCompactionOutcome(
            status, failure_class, getattr(self._agent, "_native_compaction_detail", None) if status != "committed" else None,
            context_tokens, context_tokens_at_least)
        self._agent._native_compaction_detail = None
        _emit_bypassed_attempt_telemetry(
            self._agent, self._started_at, commit_status=status, failure_class=failure_class,
            approx_tokens=self._approx_tokens, route=self._runtime.name, method=method, attempt_seed=self._seed)

    def cooldown_remaining(self) -> float:
        getter = getattr(getattr(self._agent, "context_compressor", None), "get_active_compression_failure_cooldown", None)
        if not callable(getter):
            return 0.0
        try:
            state = getter(refresh=True)
            return max(0.0, float(state.get("remaining_seconds") or 0.0)) if state else 0.0
        except Exception:
            logger.debug("native compaction cooldown lookup failed", exc_info=True)
            return 0.0

    def record_failure(self, error: str) -> None:
        """Arm the shared failure cooldown (automatic attempts only)."""
        from agent.context_compressor import _SUMMARY_FAILURE_COOLDOWN_SECONDS
        recorder = getattr(getattr(self._agent, "context_compressor", None), "_record_compression_failure_cooldown", None)
        if not callable(recorder):
            return
        try:
            recorder(_SUMMARY_FAILURE_COOLDOWN_SECONDS, error)
        except Exception:
            logger.debug("native compaction cooldown persist failed", exc_info=True)

    def begin(self) -> None:
        """The compaction status and activity heartbeat while the native operation runs."""
        from agent.conversation_compression import COMPACTION_STATUS, _CompressionActivityHeartbeat
        from agent.session_activity import compaction_persists_session_activity
        with contextlib.suppress(Exception):
            self._agent._emit_status(COMPACTION_STATUS)
        # A background pass (cache_expiry, idle outside a turn) keeps liveness without advancing durable recency.
        persist = compaction_persists_session_activity(self._agent, (self._seed or {}).get("trigger_source"))
        self._heartbeat = _CompressionActivityHeartbeat(self._agent, emit_client_status=True,
                                                        persist_activity=persist).start()

    def end(self, ok: bool) -> None:
        if self._heartbeat is not None:
            self._heartbeat.stop("context compression completed" if ok else "context compression failed")
            self._heartbeat = None

    def committed(self, outcome: Any) -> None:
        """The runtime compacted its own session: record the boundary (from the compaction's own usage when the outcome
        reports it, else resetting the host's estimate so the next native turn's real usage is the first check), record
        the attempt and announce it."""
        from agent.conversation_compression import _emit_compaction_done, _reset_read_dedup_caches
        agent = self._agent
        if hasattr(outcome, "compaction_usage"):
            self.recorded_from(outcome)
        else:
            self.awaiting_usage()
        context_tokens, at_least = (_positive_int(getattr(outcome, name, None))
                                    for name in ("context_tokens", "context_tokens_at_least"))
        compressor = getattr(agent, "context_compressor", None)
        if context_tokens is not None and compressor is not None:
            compressor.last_prompt_tokens = context_tokens  # the compacted size, not the compaction call's input
        _reset_read_dedup_caches(self.task_id, session_id=agent.session_id or "")
        self.record("committed", None, method="provider", context_tokens=context_tokens,
                    context_tokens_at_least=at_least if context_tokens is None else None)
        _emit_compaction_done(agent)

    def recorded_from(self, outcome: Any) -> None:
        """The boundary and usage the native compaction itself reported (bookkeeping never fails the commit)."""
        agent = self._agent
        try:
            host = NativeHost(agent, self._runtime)
            host.record_compaction(thread_id=getattr(outcome, "thread_id", None), turn_id=getattr(outcome, "turn_id", None),
                                   has_usage=bool(outcome.compaction_usage), forced=True, approx_tokens=self._approx_tokens)
            # An empty usage report must consume the pending verdict; minimal engines may lack update_from_response.
            if hasattr(agent.context_compressor, "update_from_response"):
                host.record_usage(outcome.compaction_usage, self.messages,
                                  context_window=getattr(outcome, "context_window", None))
        except Exception:
            logger.debug("%s compaction bookkeeping failed", self._runtime.name, exc_info=True)

    def awaiting_usage(self) -> None:
        """No usage from the compaction: the next native turn's real usage is the first check."""
        from agent.usage_anchor import set_usage_anchor
        agent = self._agent
        compressor = getattr(agent, "context_compressor", None)
        if compressor is not None:
            compressor.compression_count = getattr(compressor, "compression_count", 0) + 1
            compressor.last_prompt_tokens, compressor.last_completion_tokens = -1, 0
            checkpoint = getattr(compressor, "note_native_compaction_checkpoint", None)
            if callable(checkpoint):
                checkpoint()
            else:
                compressor.awaiting_real_usage_after_compression = True
                compressor.last_compression_rough_tokens = 0
            record_boundary = getattr(type(compressor), "record_completed_compaction", None)
            if callable(record_boundary):
                record_boundary(compressor, used_fallback=False)
            elif hasattr(compressor, "_verify_compaction_cleared_threshold"):
                compressor._verify_compaction_cleared_threshold = True
        set_usage_anchor(agent, None)
        # Preflight must not compare this unchanged transcript mirror with the stale pre-boundary estimate.
        agent._native_compaction_committed_preflight = True
        agent._native_compaction_awaiting_usage = True
        agent._last_compaction_in_place = False
