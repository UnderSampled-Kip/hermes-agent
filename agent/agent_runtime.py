"""Whole-turn agent runtimes behind one contract (ordinary Hermes, and runtime plugins such as Codex and Claude Code).

Distinct from the two existing seams, which it does not replace:
* ``agent.transports.ProviderTransport`` is the WIRE data path of one api_mode (messages -> kwargs -> response); the
  host keeps the model/tool loop, interrupts and retries. An external agent runtime OWNS the model+tool loop and its own session.
* Provider profiles (``plugins/model-providers``) own endpoint/auth/catalog. A runtime is selected independently
  (top-level ``runtime:`` in the profile, or an explicit per-run/session selection) over whatever provider auth
  resolved; it never replaces the caller's provider or model selection. An external runtime (Codex app-server, a plugin)
  authenticates and routes through its OWN login/settings, so the Hermes-resolved credential/endpoint are not used
  (documented in website/docs/user-guide/features/agent-runtimes.md). ``model.openai_runtime`` is a deprecated shim.

The host owns approvals (``tools.approval`` callbacks), tools, history, and compaction policy; a runtime adapts them.
Competing integrations (other authors' open PRs) can register a ``AgentRuntime`` instead of adding new per-vendor
branches to the turn loop, switch, interrupt and compaction code. Ordinary Hermes is the first implementation:
``HermesRuntime.run_turn`` executes the host-prepared turn (agent/hermes_runtime.py) and is what ``runtime: default``
selects. Runtime plugins subclass ``agent.native_runtime_host.NativeRuntime``, whose hooks get a service view, not the agent.
"""
from __future__ import annotations

import enum
import logging
import threading
import weakref
from abc import ABC, abstractmethod
from typing import Any, Optional

from agent.runtime_async_events import AsyncAdmission, AsyncEvent, AsyncOutcome
from agent.runtime_turn_result import TurnResult
from agent.provider_registry import ProviderRegistry, lower_key
from registration_lifecycle import UnloadGuard

logger = logging.getLogger(__name__)

DEFAULT_RUNTIME = "default"
POST_FINAL_WORK = ("none", "host", "runtime")
PROGRESS = ("none", "turn", "host")


class Release(enum.Enum):
    """What ``release_after_turn`` did. Foreground completion is not owner retirement: PENDING means work the runtime
    owns is still running, so the session (connection, reader, launch-scoped callbacks) was deliberately kept."""
    NONE = "none"          # no live session
    RELEASED = "released"  # the adapter session was closed (a durable native binding is kept)
    PENDING = "pending"    # kept: the runtime still owns pending work
    RETAINED = "retained"  # kept: no pending work, but the runtime's session lives for the whole conversation


class AgentRuntime(ABC):
    name: str                     # the public runtime identifier used in `runtime:` / per-run selection
    api_mode: str                 # api_mode the resolver stamps when this runtime is selected
    session_attr: Optional[str] = None    # agent attribute holding the live adapter session
    # Who owns work that continues after the foreground turn settled. "none" (the default for an extension): nothing does;
    # the host may close the session at any time. "host": ordinary Hermes, whose background delegations and processes
    # live in host registries and report through the completion queue; the runtime holds nothing. "runtime": this runtime
    # keeps the native connection/reader and the LAUNCH-scoped approval/host callbacks (see
    # agent.transports.native_host_scope.work_owner) while it OBSERVES that work running, must implement
    # ``pending_work``, and on retirement must report each pending item stopped through its own typed event path. The
    # guarantee covers only work the runtime can observe; it is not a promise that work lasts until terminal (owner
    # retirement, a crash or a hard stop ends it) and says nothing about work its protocol never reports.
    post_final_work: str = "none"
    # How the runtime shows work BEFORE its final. "none" (the default): nothing is shown until the final. "turn": it
    # publishes through the ``RuntimeProgress`` the host passes as ``progress=`` (agent/runtime_progress.py), onto the
    # display callbacks the host already attaches for ordinary Hermes. "host": the ordinary loop calls those callbacks
    # itself and no publisher is passed. Progress is display only; the final and canonical messages settle separately.
    progress: str = "none"
    display_name: str = ""  # how status lines name it (default: ``name``)
    # Native auto-compaction reports a WINDOW (the runtime's safety margin may trigger before it), not a limit.
    compaction_limit_is_window: bool = False
    # The native session admits ONE live writer: another process cannot resume it while this one holds it. Out-of-turn
    # host work (manual and hygiene compaction, API transcript mutation) then goes through the live cached agent,
    # never a temporary one whose eviction would end the real context.
    exclusive_session: bool = False
    # A failed turn whose error the host classifies as rate limit / billing may continue on ordinary Hermes through
    # the configured fallback chain (the same user turn, its native API calls counted). Never for a missing runtime.
    rate_limit_fallback: bool = False
    # Effort words the runtime runs as its own harness mode wherever the route's ladder reaches ``max``.
    harness_efforts: tuple[str, ...] = ()
    # Attached images reach the runtime as file references in the prompt text, never as native content parts.
    text_image_refs: bool = False

    @abstractmethod
    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        """Whether the already-resolved provider/auth route can serve this runtime (never changes the route)."""

    def run_turn(self, agent: Any, **turn: Any) -> TurnResult:
        """Run one whole turn and return the canonical ``TurnResult`` (agent/runtime_turn_result.py: build it with
        ``turn_result``). ``completed`` is explicit terminal proof, never inferred from text; ``messages`` extends the
        host's list in place; ``agent_persisted=True`` means this runtime already wrote the rows (exactly once)."""
        raise NotImplementedError(f"{self.name} does not own the turn")

    def session(self, agent: Any) -> Any:
        return getattr(agent, self.session_attr, None) if self.session_attr else None

    def close_session(self, agent: Any) -> None:
        """Retire the adapter session (OWNER RETIREMENT: explicit close, runtime switch, cache pressure eviction, finite
        one-shot turns). It ends any pending work the runtime owns and, for ``post_final_work == "runtime"``, publishes
        each pending item once as stopped (never completed) through the runtime's typed event path, so a late
        completion cannot report it twice. Nothing is promised to survive it, a crash promises nothing either, and work
        the runtime never observed is ended without a report. The durable native binding (thread/session id) is kept."""

    def pending_work(self, agent: Any) -> tuple[str, ...]:
        """Ids of work THIS RUNTIME still owns and can SEE after the foreground turn settled (empty when none or when
        ``post_final_work`` is not "runtime"). Called between turns; the host reads it, never mutates it. It reflects
        the runtime's own observations (a terminal event clears an item), so unobservable work is absent, and an item
        whose terminal event never arrives stays listed until retirement; hosts therefore bound any deferral."""
        return ()

    def release_after_turn(self, agent: Any, *, finite: bool = False) -> Release:
        """Between turns of a long-lived agent: free what can be freed WITHOUT ending owned work. Never retires a
        session while ``pending_work`` is non-empty, whatever ``post_final_work`` declared. ``finite``: the hosting
        surface ran a one-shot turn (as a process exit would end it); a runtime may retire what that exit would."""
        if self.session(agent) is None:
            return Release.NONE
        if finite:
            return Release.RETAINED
        if self.pending_work(agent):
            return Release.PENDING
        self.close_session(agent)
        return Release.RELEASED

    def compact(self, agent: Any, **kw: Any) -> Optional[tuple]:
        """Native manual compaction, or None when the runtime exposes none (the host then refuses)."""
        return None

    @property
    def supports_manual_compaction(self) -> bool:
        return type(self).compact is not AgentRuntime.compact

    def native_auto_compaction(self, agent: Any) -> bool:
        """True when the runtime itself compacts automatically, so the host must not run its own pass."""
        return False

    def compaction_policy_error(self, policy: Any) -> Optional[str]:
        """Why this runtime cannot honour ``policy`` (``agent.auto_compaction.AutoCompactionPolicy``), or None."""
        return None

    def availability(self, config: dict) -> tuple[bool, str]:
        """Whether the runtime's native CLI/dependency is usable under ``config`` and a version or reason (agent-free;
        selection switches report it). (True, "") when the runtime cannot tell."""
        return True, ""

    def native_client(self, *, binary: str = "", home: Optional[str] = None) -> Any:
        """A short-lived client (context manager) of the runtime's native CLI for host-side setup outside any
        conversation (config migration queries), or raises when the runtime has none."""
        raise NotImplementedError(f"{self.name} exposes no native client")

    def native_compaction_limit(self, policy: Any) -> tuple[Optional[int], str]:
        """(limit, source) of the runtime's own auto-compaction when the policy sets none; source ``"disabled"`` when
        its launch environment turned it off. (None, "") when it cannot tell."""
        return None, ""

    def request_interrupt(self, agent: Any) -> None:
        """Interrupt the live adapter session (host abort/drain paths call this for every external runtime)."""
        request = getattr(self.session(agent), "request_interrupt", None)
        if callable(request):
            request()

    def admit_async_event(self, agent: Any, event: AsyncEvent) -> AsyncAdmission:
        """Offer a host-asserted task/peer event to the live session as automated input, never as a controller
        instruction (that is ``steer``). The answer says what the runtime did, not what the model made of it
        (``agent/runtime_async_events.py``); anything not accepted leaves the host's completion route in charge."""
        return AsyncAdmission(AsyncOutcome.UNSUPPORTED, f"{self.name} has no non-controller ingress")


class HermesRuntime(AgentRuntime):
    """Ordinary Hermes, dispatched like native runtimes: it owns its primary client, loop state and model/tool
    iteration (agent/hermes_runtime.py); the host keeps admission, preparation, persistence and delivery."""
    name, api_mode = DEFAULT_RUNTIME, ""
    progress = "host"
    post_final_work = "host"  # background delegation/processes are host-owned (process registry + completion queue)

    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        return True

    def run_turn(self, agent: Any, **turn: Any) -> TurnResult:
        from agent.hermes_runtime import run_turn
        return run_turn(agent, **turn)

    def admit_async_event(self, agent: Any, event: AsyncEvent) -> AsyncAdmission:
        # The ordinary loop has no non-controller mid-turn ingress: completions ride the completion queue and the
        # session FIFO, which the host's wake route already serves.
        return AsyncAdmission(AsyncOutcome.UNSUPPORTED, "host_route")


def _admit_on_session(session: Any, event: AsyncEvent) -> AsyncAdmission:
    """The adapter session owns the native protocol; a runtime with no live session has nothing to admit into."""
    admit = getattr(session, "admit_async", None)
    if not callable(admit):
        return AsyncAdmission(AsyncOutcome.DEFERRED, "no_live_native_session")
    return admit(event)


_runtime_registry: ProviderRegistry[AgentRuntime] = ProviderRegistry(
    label="Agent runtime", provider_cls=AgentRuntime, logger=logger, normalize=lower_key,
)


def register_runtime(runtime: AgentRuntime, *, scope: Optional[str] = None) -> None:
    """Register a runtime (built-in, or a plugin's in its profile ``scope``). Names and api_modes share one lookup
    namespace and are unique within what a profile sees.

    The resolver stamps ``api_mode`` while users select by ``name``; both resolve to the same runtime, so a runtime whose
    name and api_mode differ still dispatches (never silently falls back to ordinary Hermes). A scoped registration
    under an existing name replaces it for that profile; the plugin lease restores the displaced one on unload.
    """
    name, mode = lower_key(runtime.name), str(runtime.api_mode or "").strip().lower()
    if runtime.progress not in PROGRESS:
        raise ValueError(f"runtime {name!r}: progress must be one of {PROGRESS}, got {runtime.progress!r}")
    if runtime.post_final_work not in POST_FINAL_WORK:
        raise ValueError(f"runtime {name!r}: post_final_work must be one of {POST_FINAL_WORK}, got {runtime.post_final_work!r}")
    if runtime.post_final_work == "runtime" and type(runtime).pending_work is AgentRuntime.pending_work:
        raise ValueError(f"runtime {name!r} declares post_final_work='runtime' but does not implement pending_work")
    for owner in _runtime_registry.list_providers(scope=scope):
        if lower_key(owner.name) == name:
            if scope is None and type(owner) is not type(runtime):
                raise ValueError(f"runtime identifier {name!r} collides with runtime {owner.name!r}")
        elif {name, mode} & {lower_key(owner.name), owner.api_mode} - {""}:
            raise ValueError(f"runtime identifier {name!r}/{mode!r} collides with runtime {owner.name!r}")
    _runtime_registry.register(runtime, scope=scope)


def register_runtime_provider(runtime: AgentRuntime, *, scope: Optional[str] = None) -> AgentRuntime:
    """The ``PluginContext.register_runtime_provider`` registrar: ``register_runtime`` in the plugin's profile scope,
    for a ``NativeRuntime`` only (its entry points receive views, never the agent). Raw ``AgentRuntime`` hooks are
    the in-tree runtime's (Hermes), registered through ``register_runtime``."""
    from agent.native_runtime_host import plugin_runtime_error
    error = plugin_runtime_error(runtime)
    if error:
        raise ValueError(error)
    register_runtime(runtime, scope=scope)
    return runtime


def get_runtime(name_or_api_mode: Optional[str]) -> Optional[AgentRuntime]:
    """The live registration the active profile sees under this name or api_mode."""
    key = str(name_or_api_mode or "").strip().lower()
    return _runtime_registry.get_provider(key) or next(
        (rt for rt in _runtime_registry.list_providers() if key and rt.api_mode == key), None)


def external_runtimes() -> list[AgentRuntime]:
    return [r for r in _runtime_registry.list_providers() if r.api_mode]


def external_api_modes() -> frozenset:
    return frozenset(r.api_mode for r in external_runtimes())


def is_external_api_mode(api_mode: Optional[str]) -> bool:
    return str(api_mode or "") in external_api_modes()


def runtime_names() -> frozenset:
    return frozenset(r.name for r in _runtime_registry.list_providers())


def exclusive_api_mode(api_mode: Optional[str]) -> bool:
    """The api_mode selects a registered ``exclusive_session`` runtime (one live writer per native session)."""
    runtime = get_runtime(api_mode) if api_mode else None
    return bool(runtime is not None and runtime.api_mode and runtime.exclusive_session)


def live_native_session(agent: Any) -> Any:
    """The live native session of the external runtime owning this agent's api_mode, or None."""
    runtime = get_runtime_for_agent(agent)
    return runtime.session(agent) if runtime is not None and runtime.api_mode else None


register_runtime(HermesRuntime())

# The scoped-provider registrar and its unload lease use the ProviderRegistry module surface; registering through
# it still validates. ``_REGISTRY`` is the same global map (test hook), not a second registry.
_runtime_registry.export(globals())
register_provider = register_runtime_provider
_REGISTRY = _runtime_registry._providers


def get_runtime_for_agent(agent: Any, name_or_api_mode: Optional[str] = None) -> Optional[AgentRuntime]:
    """The runtime generation that created this agent's session when it answers to ``name_or_api_mode`` (default: the
    agent's api_mode), else the live registration. A registry lease controls future selection; it does not revoke the
    reference that cleanup of a session created before a plugin reload/unload needs. Whether that generation may
    still start work is ``begin_runtime_turn``'s decision."""
    key = str(name_or_api_mode if name_or_api_mode is not None else getattr(agent, "api_mode", "") or "").strip().lower()
    owner = getattr(agent, "_agent_runtime_ref", None)
    if owner is not None and key and key in {lower_key(owner.name), str(owner.api_mode or "").lower()}:
        return owner
    return get_runtime(key)


def turn_runtime(agent: Any) -> AgentRuntime:
    """The runtime that executes host-initiated work for this agent's api_mode: its session's owner generation or the
    live registration, else ordinary Hermes when the mode is a provider transport. A stamped mode that is neither (a
    removed or never-loaded runtime plugin) raises ``RuntimeSelectionError`` instead of becoming Hermes."""
    runtime = get_runtime_for_agent(agent)
    if runtime is not None:
        return runtime
    mode = str(getattr(agent, "api_mode", "") or "").strip().lower()
    if mode:
        from agent.transports import registered_api_modes
        from hermes_cli.runtime_provider import _VALID_API_MODES, RuntimeSelectionError
        if mode not in _VALID_API_MODES and mode not in registered_api_modes():
            raise RuntimeSelectionError(f"api_mode {mode!r} does not identify a registered runtime or provider "
                                        f"transport; registered runtimes: {sorted(runtime_names())}")
    return get_runtime(DEFAULT_RUNTIME)


def runtimes_for_agent(agent: Any) -> list[AgentRuntime]:
    """External registrations, with this agent's owner generation in its logical slot (bulk lifecycle enumeration)."""
    owner = getattr(agent, "_agent_runtime_ref", None)
    runtimes = list(external_runtimes())
    if owner is not None and owner.api_mode:
        # A reload may replace the live provider while this agent still owns the same session attribute through the
        # old instance. Keep unrelated registrations, but let the owner occupy its name/api_mode slot for this agent.
        runtimes = [rt for rt in runtimes if rt is owner or (rt.name != owner.name and rt.api_mode != owner.api_mode)]
        if owner not in runtimes:
            runtimes.insert(0, owner)
    return runtimes


def _drop_owner(agent: Any, runtime: AgentRuntime) -> None:
    if getattr(agent, "_agent_runtime_ref", None) is runtime:
        del agent._agent_runtime_ref


def pending_runtime_work(agent: Any) -> tuple[str, ...]:
    """Work any external runtime still owns for this agent after its foreground settled (what eviction must not end)."""
    pending: list[str] = []
    for runtime in runtimes_for_agent(agent):
        if runtime.session(agent) is not None:
            try:
                pending.extend(runtime.pending_work(agent))
            except Exception:
                logger.debug("runtime %s pending_work failed", runtime.name, exc_info=True)
    return tuple(pending)


def release_after_turn(agent: Any, *, finite: bool = False) -> dict[str, Release]:
    """The gateway's between-turns release, for every external runtime holding a live session for this agent
    (``finite``: after a one-shot viewer turn)."""
    outcomes: dict[str, Release] = {}
    for runtime in runtimes_for_agent(agent):
        if runtime.session(agent) is not None:
            try:
                outcomes[runtime.name] = runtime.release_after_turn(agent, finite=finite)
            except Exception:
                logger.warning("runtime %s release_after_turn failed", runtime.name, exc_info=True)
                continue
            if outcomes[runtime.name] is Release.RELEASED:
                _drop_owner(agent, runtime)
    return outcomes


def close_runtime_sessions(agent: Any) -> None:
    """Close every live adapter session the agent holds (agent.close()); durable native bindings are kept."""
    for runtime in runtimes_for_agent(agent):
        if runtime.session(agent) is not None:
            runtime.close_session(agent)
    if hasattr(agent, "_agent_runtime_ref"):
        del agent._agent_runtime_ref


# -- Admission and plugin unload ------------------------------------------------------------------------------------
# Host-initiated work entering an external runtime (a turn, a native compaction, an async-event admission) is admitted
# by ``begin_runtime_turn`` and counted until ``end_runtime_turn``. Admitted agents are the host's only index from a
# runtime to the agents it serves: a weak map, consulted by the plugin unload guard under the same lock, so a check
# cannot be invalidated by an admission racing the teardown it authorises. The lock is never held while plugin
# ``on_unload`` callbacks run (the ledger retires first, then disposes).
_lifecycle_lock = threading.RLock()
_owner_bound: dict[int, weakref.ref] = {}
_in_flight: dict[int, tuple[AgentRuntime, str, int]] = {}  # agent id -> (runtime, work label, depth)
_retired: weakref.WeakSet = weakref.WeakSet()


def _forget_owner_bound(key: int, ref: weakref.ref) -> None:
    if _owner_bound.get(key) is ref:
        _owner_bound.pop(key, None)


def begin_runtime_turn(agent: Any, runtime: AgentRuntime, kind: str = "foreground_turn") -> bool:
    """Admit host-initiated work for ``agent`` into ``runtime``: bind the agent to that generation and count the work
    as active until ``end_runtime_turn``. False (fail closed) unless ``runtime`` is still the live, unretired
    registration: a generation that was unloaded or replaced never executes again, even for an agent that owns its
    session. The owner reference stays for cleanup (``release_after_turn``, ``close_runtime_sessions``, interrupt),
    which never goes through admission."""
    with _lifecycle_lock:
        if not _admit(agent, runtime, kind):
            return False
        agent._agent_runtime_ref = runtime
        key = id(agent)
        if key not in _owner_bound:
            _owner_bound[key] = weakref.ref(agent, lambda dead, key=key: _forget_owner_bound(key, dead))
        return True


def _admit(agent: Any, runtime: AgentRuntime, kind: str) -> bool:
    """Under ``_lifecycle_lock``: count work in flight for ``agent`` if ``runtime`` is the live, unretired generation."""
    if runtime in _retired or get_runtime(runtime.name) is not runtime:
        return False
    key = id(agent)
    _, label, depth = _in_flight.get(key, (runtime, f"{kind}:{getattr(agent, 'session_id', '') or key}", 0))
    _in_flight[key] = (runtime, label, depth + 1)
    return True


def end_runtime_turn(agent: Any) -> None:
    with _lifecycle_lock:
        key = id(agent)
        runtime, kind, depth = _in_flight.get(key, (None, "", 0))
        if depth > 1:
            _in_flight[key] = (runtime, kind, depth - 1)
        else:
            _in_flight.pop(key, None)


def active_runtime_work(runtime: AgentRuntime) -> tuple[str, ...]:
    """Work ``runtime`` owns for the agents admitted into it: admitted work still in flight, plus the runtime's own
    ``pending_work`` of each live session it owns. A session with no pending work is not active work (an idle session
    is released through its owner reference after unload). A ``pending_work`` that raises cannot be proven idle, so it
    counts as active. Called under the admission lock: ``session``/``pending_work`` must observe, never block."""
    with _lifecycle_lock:
        work = [label for busy, label, _ in _in_flight.values() if busy is runtime]
        for ref in list(_owner_bound.values()):
            agent = ref()
            if agent is None or getattr(agent, "_agent_runtime_ref", None) is not runtime or runtime.session(agent) is None:
                continue
            try:
                work.extend(runtime.pending_work(agent))
            except Exception:
                logger.warning("runtime %s pending_work failed during unload check", runtime.name, exc_info=True)
                work.append("pending_work_unavailable")
    return tuple(work)


def admit_async_event(agent: Any, event: AsyncEvent) -> AsyncAdmission:
    """Offer an automated event to the generation that owns this agent's session (never its replacement), else the
    live runtime for its api_mode. A retired generation is refused by the host without being entered; an admission
    into a live one is admitted work, so it cannot race that runtime's unload."""
    runtime = get_runtime_for_agent(agent) or get_runtime(DEFAULT_RUNTIME)
    if not runtime.api_mode:
        return runtime.admit_async_event(agent, event)
    with _lifecycle_lock:  # admitted without taking ownership: the session's owner is whoever created it
        admitted = _admit(agent, runtime, "async_admission")
    if not admitted:
        return AsyncAdmission(AsyncOutcome.REFUSED, f"runtime {runtime.name!r} was unloaded or replaced (plugin reload)")
    try:
        return runtime.admit_async_event(agent, event)
    finally:
        end_runtime_turn(agent)


def unload_guard(runtime: AgentRuntime) -> UnloadGuard:
    """The veto the scoped-provider registrar attaches to a plugin runtime's ledger entry (no product names)."""
    return UnloadGuard(active_work=lambda: active_runtime_work(runtime), hold=lambda: _lifecycle_lock,
                       retire=lambda: _retired.add(runtime))
