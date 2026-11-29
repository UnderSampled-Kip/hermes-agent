"""Whole-turn agent runtimes behind one contract (ordinary Hermes, and runtime plugins such as Codex and Claude Code).

Distinct from the two existing seams, which it does not replace:
* ``agent.transports.ProviderTransport`` is the WIRE data path of one api_mode (messages -> kwargs -> response); the
  host keeps the model/tool loop, interrupts and retries. An external agent runtime OWNS the model+tool loop and its own session.
* Provider profiles (``plugins/model-providers``) own endpoint/auth/catalog. A runtime is selected independently
  (top-level ``runtime:`` in the profile, or an explicit per-run/session selection) over whatever provider auth
  resolved; it never replaces the caller's provider or model selection. An external runtime (Codex app-server, a plugin)
  authenticates and routes through its OWN login/settings, so the Hermes-resolved credential/endpoint are not used
  (documented in website/docs/user-guide/features/agent-runtimes.md). ``model.openai_runtime`` is a deprecated shim.

The host owns approvals (``approval.gate`` callbacks), tools, history, and compaction policy; a runtime adapts them.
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
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.runtime_turn_result import TurnResult
from agent.provider_registry import ProviderRegistry, lower_key
from hermes_constants import normalize_scope
from registration_lifecycle import UnloadGuard

logger = logging.getLogger(__name__)

DEFAULT_RUNTIME = "default"
POST_FINAL_WORK = ("none", "host", "runtime")
PROGRESS = ("none", "turn", "host")
INACTIVITY_REPORT_S = 1800.0  # how long a released runtime stays silent before it is reported


class Release(enum.Enum):
    """What ``release_after_turn`` did. Foreground completion is not owner retirement: PENDING means work the runtime
    owns is still running, so the session (connection, reader, launch-scoped callbacks) was deliberately kept."""
    NONE = "none"          # no live session
    RELEASED = "released"  # the adapter session was closed (a durable native binding is kept)
    PENDING = "pending"    # kept: the runtime still owns pending work
    RETAINED = "retained"  # kept: no pending work, but the runtime's session lives for the whole conversation


class Fate(str, enum.Enum):
    """What ``send`` did with a message: where it is now, never what the model made of it."""
    DELIVERED = "delivered"  # the session or host took it; the model reads it at its next step, which can be a later turn
    QUEUED = "queued"        # held for a boundary of the running turn; a turn ending first hands it back in its result
    MISSED = "missed"        # nothing took it: the caller still owns the text


@dataclass(frozen=True)
class SessionRef:
    """Where a message goes: the live ``agent`` (None: none is loaded) and how to start a turn for it. ``start_turn(text,
    external)`` says whether the host took the turn; without it a MISSED message stays with the caller."""
    agent: Any = None
    start_turn: Optional[Callable[[str, bool], bool]] = None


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
    # Other spellings accepted wherever a runtime NAME is (``--runtime``, ``runtime.agent``, ``provider_defaults``);
    # the canonical ``name`` is what gets stored and reported.
    spellings: tuple[str, ...] = ()
    # FORWARDING a real provider's route to this runtime. ``forward_api_modes``: the wire formats (the provider's ordinary
    # api_mode, e.g. ``anthropic_messages``) of an endpoint the runtime can be pointed at; empty = it cannot be (the
    # runtime then serves only providers ``eligible`` accepts, on its own login). ``forward_credentials``: the credential
    # kinds it can inject ("api_key", "bearer"); a credential of another kind (an OAuth login) is a selection error.
    # The runtime's OWN provider (``ProviderProfile.runtime``) is never forwarded anything: it uses its own login.
    forward_api_modes: tuple[str, ...] = ()
    forward_credentials: tuple[str, ...] = ()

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
        whose terminal event never arrives stays listed until retirement; hosts therefore bound any deferral, except
        ``release``, which reports the silence instead."""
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

    def release(self, agent: Any, on_closed: Callable[[], None]) -> None:
        """The final went out and nothing more is asked of this session: keep it while ``pending_work`` is non-empty, then
        close it, and call ``on_closed`` once it is closed, however that happened. Never blocks and has no deadline, so
        unlike ``close_session`` it ends no work; unlike ``release_after_turn`` no later turn is expected, though one may
        still come and takes the session back. Callers go through the module-level ``release``."""
        self.close_session(agent)
        on_closed()

    def idle_seconds(self, agent: Any) -> float:
        """Seconds since this session last showed any sign of its pending work (0.0 when it cannot tell): ``pending_work``
        lists what has not ended, which a lost terminal event can leave listed forever."""
        return 0.0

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

    def send(self, agent: Any, text: str, *, external: bool = False, interrupt: bool = False) -> Fate:
        """Take ``text`` into the turn running on this session, or MISSED. ``external``: it is not from the controller,
        so the runtime's carrier must not give it user authority. ``interrupt``: the controller's explicit redirect, which
        may cut the work in progress; without it the text joins the turn at its next boundary and cuts nothing. Text a
        turn could not deliver before it ended comes back in the result, ``pending_steer`` or ``pending_external``; the
        latter must never run as a user turn. Callers go through the module-level ``send``."""
        return Fate.MISSED

    def stop_surviving_writer(self, binding: Callable[[str], Any]) -> bool:
        """End what a dead host process left running the conversation whose binding ``binding(key)`` reads, so that "it
        stopped" is true. Never a writer with a live owner. False when one may still be running; nothing to do for a
        runtime whose native process ends with its owner."""
        return True

    def export_context(self, source: Any, *, allow_model: bool = True) -> Any:
        """A portable copy of this runtime's CURRENT working context of the conversation ``source``
        (``agent.runtime_context.ContextSource``, a read-only view: no agent, no live session) as a ``ContextExport``,
        or None when the runtime exports none. It must not change the source: no binding, transcript or native session
        write, and any model call runs in an isolated or disposable context. ``allow_model=False`` forbids a model call
        for this request. Admission and source selection are the host's (``agent.runtime_context``)."""
        return None

    def context_checkpoint(self, model_config: dict) -> Optional[int]:
        """The newest Hermes row this runtime's native session of the conversation has seen (its binding checkpoint,
        read from the session's ``model_config``), or None when it holds no native context for it. Cheap: no I/O."""
        return None


class HermesRuntime(AgentRuntime):
    """Ordinary Hermes, dispatched like native runtimes: it owns its primary client, loop state and model/tool
    iteration (agent/hermes_runtime.py); the host keeps admission, preparation, persistence and delivery."""
    name, api_mode = DEFAULT_RUNTIME, ""
    spellings = ("hermes",)
    progress = "host"
    post_final_work = "host"  # background delegation/processes are host-owned (process registry + completion queue)

    def eligible(self, provider: str, requested_provider: str = "") -> bool:
        return True

    def run_turn(self, agent: Any, **turn: Any) -> TurnResult:
        from agent.hermes_runtime import run_turn
        agent._turn_running = True
        try:
            return run_turn(agent, **turn)
        finally:
            agent._turn_running = False

    def send(self, agent: Any, text: str, *, external: bool = False, interrupt: bool = False) -> Fate:
        """Held for the ordinary loop to drain before its next model request. An idle agent would only hold it until
        some later turn, so it is MISSED. ``interrupt`` changes nothing here: the loop's own redirect is
        ``AIAgent.redirect``."""
        if not getattr(agent, "_turn_running", False):
            return Fate.MISSED
        if external:
            agent.queue_external(text)
            return Fate.QUEUED
        return Fate.QUEUED if agent.steer(text) else Fate.MISSED

    def export_context(self, source: Any, *, allow_model: bool = True) -> Any:
        from agent.runtime_context import hermes_context
        return hermes_context(source, self.name)


_runtime_registry: ProviderRegistry[AgentRuntime] = ProviderRegistry(
    label="Agent runtime", provider_cls=AgentRuntime, logger=logger, normalize=lower_key,
)
# The profile scope each runtime generation was registered in: a replacement adopts a session only within it.
_registered_scope: "weakref.WeakKeyDictionary[AgentRuntime, Optional[str]]" = weakref.WeakKeyDictionary()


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
    spelled = {lower_key(s) for s in runtime.spellings}
    for owner in _runtime_registry.list_providers(scope=scope):
        if lower_key(owner.name) == name:
            if scope is None and type(owner) is not type(runtime):
                raise ValueError(f"runtime identifier {name!r} collides with runtime {owner.name!r}")
        elif ({name, mode} | spelled) & ({lower_key(owner.name), owner.api_mode} | {lower_key(s) for s in owner.spellings}) - {""}:
            raise ValueError(f"runtime identifier {name!r}/{mode!r} collides with runtime {owner.name!r}")
    _runtime_registry.register(runtime, scope=scope)
    _registered_scope[runtime] = normalize_scope(scope)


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
        (rt for rt in _runtime_registry.list_providers() if key and (rt.api_mode == key or key in rt.spellings)), None)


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
    removed or never-loaded runtime plugin) raises ``RuntimeSelectionError`` instead of becoming Hermes. An idle session
    whose generation a plugin reload replaced is first retired through that generation (``_retire_replaced_owner``), so
    the work runs on the replacement, which resumes the durable native binding."""
    _retire_replaced_owner(agent)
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


@dataclass(eq=False)
class _Released:
    """A session between its ``release`` and its close. Holds the agent: nothing else may, once its final went out."""
    agent: Any
    runtime: AgentRuntime
    report_to: Optional[SessionRef]
    on_closed: Optional[Callable[[], None]]
    closed: threading.Event
    watcher: Optional[threading.Thread] = None


_released: dict[int, _Released] = {}  # agent id -> its release; under ``_lifecycle_lock``


def _report_inactive(held: _Released, idle: float) -> bool:
    """Say the session went quiet; True once someone took that. Nothing is stopped: only its owner knows if it should be."""
    runtime, agent = held.runtime, held.agent
    text = (f"Released {runtime.display_name or runtime.name} session {getattr(agent, 'session_id', None) or id(agent)} "
            f"has been silent for {int(idle // 60)} minutes with work still pending: "
            f"{', '.join(runtime.pending_work(agent))}. It keeps running until stopped.")
    logger.warning(text)
    return held.report_to is not None and send(held.report_to, text, external=True) is not Fate.MISSED


def _watch_released(held: _Released) -> None:
    """One thread per released session: reports each silence once, and finishes the release when the session closes."""
    reported, wait = False, INACTIVITY_REPORT_S
    while not held.closed.wait(wait):
        idle = held.runtime.idle_seconds(held.agent)
        wait = max(INACTIVITY_REPORT_S - idle, 0.0) or INACTIVITY_REPORT_S
        if idle < INACTIVITY_REPORT_S:
            reported = False
        elif not reported:
            reported = _report_inactive(held, idle)
    with _lifecycle_lock:
        if _released.get(id(held.agent)) is not held:
            return  # a new turn took the session back
        del _released[id(held.agent)]
    held.runtime.close_session(held.agent)
    _drop_owner(held.agent, held.runtime)
    if held.on_closed is not None:
        held.on_closed()


def release(agent: Any, *, report_to: Optional[SessionRef] = None, on_closed: Optional[Callable[[], None]] = None) -> None:
    """The final went out: the session outlives it only as long as its work does, then closes. Never blocks; with nothing
    pending it closes now and ``on_closed`` has run by the time this returns. A silent session is reported to
    ``report_to`` and otherwise left alone: its work ends by itself, or by an interrupt, a forced close or shutdown."""
    from agent.memory_provider import spawn_context_thread
    runtime = next((r for r in runtimes_for_agent(agent) if r.session(agent) is not None), None)
    if runtime is None or not runtime.pending_work(agent):
        close_runtime_sessions(agent)
        if on_closed is not None:
            on_closed()
        return
    held = _Released(agent, runtime, report_to, on_closed, threading.Event())
    held.watcher = spawn_context_thread(_watch_released, name="runtime-release", args=(held,))
    with _lifecycle_lock:
        _released[id(agent)] = held
    held.watcher.start()
    runtime.release(agent, held.closed.set)


def _cancel_release(agent: Any) -> None:
    """Under ``_lifecycle_lock``: a new turn owns this session again; its session dropped the release on its own."""
    held = _released.pop(id(agent), None)
    if held is not None:
        held.closed.set()


def released_runtime_count() -> int:
    """Sessions released and not yet closed: live work nothing else counts, since no turn runs on them."""
    with _lifecycle_lock:
        return len(_released)


def released_runtime_work() -> list[dict[str, Any]]:
    """One entry per released, not yet closed session: ``{"session", "runtime", "pending", "idle_s"}`` (``idle_s``:
    the runtime's ``idle_seconds``, past ``INACTIVITY_REPORT_S`` once it was reported silent). Never raises."""
    with _lifecycle_lock:
        held_now = list(_released.values())
    work = []
    for held in held_now:
        runtime, agent = held.runtime, held.agent
        try:
            pending, idle = len(runtime.pending_work(agent)) or 1, float(runtime.idle_seconds(agent))
        except Exception:
            logger.debug("runtime %s released-work check failed", runtime.name, exc_info=True)
            pending, idle = 1, 0.0
        work.append({"session": getattr(agent, "session_id", None) or None, "runtime": runtime.name,
                     "pending": pending, "idle_s": round(idle, 1)})
    return work


def _stop_released(held_now: list[_Released]) -> None:
    for held in held_now:
        held.runtime.close_session(held.agent)
        held.closed.set()
    for held in held_now:
        held.watcher.join(5.0)


def close_released_runtimes() -> None:
    """Shutdown: end what every released session still runs (each reports it stopped), and finish those releases."""
    with _lifecycle_lock:
        held_now = list(_released.values())
    _stop_released(held_now)


def stop_released(agent: Any) -> None:
    """End what this agent's released session still runs (it reports it stopped), and finish that release."""
    with _lifecycle_lock:
        held = _released.get(id(agent))
    if held is not None:
        _stop_released([held])


def close_runtime_sessions(agent: Any) -> None:
    """Close every live adapter session the agent holds (agent.close()); durable native bindings are kept."""
    for runtime in runtimes_for_agent(agent):
        if runtime.session(agent) is not None:
            runtime.close_session(agent)
    if hasattr(agent, "_agent_runtime_ref"):
        del agent._agent_runtime_ref


# -- Admission and plugin unload ------------------------------------------------------------------------------------
# Host-initiated work entering an external runtime (a turn, a native compaction, a send) is admitted by
# ``begin_runtime_turn`` and counted until ``end_runtime_turn``. Admitted agents are the host's only index from a
# runtime to the agents it serves: a weak map, consulted by the plugin unload guard under the same lock, so a check
# cannot be invalidated by an admission racing the teardown it authorises. The lock is never held while plugin
# ``on_unload`` callbacks run (the ledger retires first, then disposes).
_lifecycle_lock = threading.RLock()
_owner_bound: dict[int, weakref.ref] = {}
_in_flight: dict[int, tuple[AgentRuntime, str, int]] = {}  # agent id -> (runtime, work label, depth)
_retired: weakref.WeakSet = weakref.WeakSet()
_retiring: set[int] = set()  # agents whose replaced owner's session is being closed: admission refused until done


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
        _cancel_release(agent)
        agent._agent_runtime_ref = runtime
        key = id(agent)
        if key not in _owner_bound:
            _owner_bound[key] = weakref.ref(agent, lambda dead, key=key: _forget_owner_bound(key, dead))
        return True


def _admit(agent: Any, runtime: AgentRuntime, kind: str) -> bool:
    """Under ``_lifecycle_lock``: count work in flight for ``agent`` if ``runtime`` is the live, unretired generation."""
    key = id(agent)
    if runtime in _retired or get_runtime(runtime.name) is not runtime or key in _retiring:
        return False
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


def _send_to_session(agent: Any, text: str, external: bool, interrupt: bool = False) -> Fate:
    """Into the generation that owns this agent's session (never its replacement), else the live runtime for its
    api_mode. A retired generation is not entered; a send into a live one is admitted work, so it cannot race that
    runtime's unload. A runtime that fails has not taken the message."""
    runtime = get_runtime_for_agent(agent) or get_runtime(DEFAULT_RUNTIME)
    if runtime.api_mode:
        with _lifecycle_lock:  # admitted without taking ownership: the session's owner is whoever created it
            if not _admit(agent, runtime, "send"):
                return Fate.MISSED
    try:
        # ``interrupt`` only when asked: a runtime written before it keeps its ``send(agent, text, *, external)``.
        return runtime.send(agent, text, external=external, **({"interrupt": True} if interrupt else {}))
    except Exception:
        logger.warning("runtime %s send failed", runtime.name, exc_info=True)
        return Fate.MISSED
    finally:
        if runtime.api_mode:
            end_runtime_turn(agent)


def send(ref: SessionRef, text: str, *, external: bool = False, interrupt: bool = False) -> Fate:
    """Send ``text`` into a session: into its running turn if it has one, else into a turn the host starts for it (the
    host taking that turn is DELIVERED). ``external`` is True only when the message is not from the controller;
    ``interrupt`` only for the controller's explicit redirect (``AgentRuntime.send``)."""
    if not text or not text.strip():
        return Fate.MISSED
    if external:
        from agent.prompt_builder import quote_authority_frames
        text = quote_authority_frames(text)
    fate = _send_to_session(ref.agent, text, external, interrupt) if ref.agent is not None else Fate.MISSED
    if fate is Fate.MISSED and ref.start_turn is not None and ref.start_turn(text, external):
        return Fate.DELIVERED
    return fate


def _retire_replaced_owner(agent: Any) -> None:
    """Hand an idle conversation from a replaced generation to its replacement: close the session through the owner
    generation that created it (owner retirement; the durable native binding is kept) and drop the owner reference, so
    the next selection is the live registration, which opens its own session from that binding. The live object never
    crosses generations, and the replacement gets no authority a gateway restart would not give it. Only once the
    owner was retired by its guarded unload, for a distinct live replacement of the SAME runtime (name and api_mode)
    registered in the owner's profile scope, while the session owns no pending work and nothing is admitted for this
    agent; otherwise the owner stays and admission fails closed as before. The close runs outside the lifecycle lock,
    and this agent's admission is refused until the owner reference is gone, so no work races the teardown. A close
    that raises is not swallowed here (the successor would open the same binding while the old native session may
    still be live): owner, session and binding are kept, ``RuntimeSelectionError`` carries the cause, and the next
    turn or compaction retries the close."""
    owner = getattr(agent, "_agent_runtime_ref", None)
    if owner is None or not owner.api_mode or get_runtime_for_agent(agent) is not owner:
        return
    key = id(agent)
    with _lifecycle_lock:
        if not _replaced_by_successor(owner) or key in _retiring or key in _in_flight:
            return
        _retiring.add(key)
    try:
        if owner.session(agent) is not None and owner.pending_work(agent):
            return
        try:
            _close_replaced_session(owner, agent)
        except Exception as exc:
            from hermes_cli.runtime_provider import RuntimeSelectionError
            raise RuntimeSelectionError(
                f"runtime {owner.name!r} was replaced (plugin reload), but its session could not be closed "
                f"({type(exc).__name__}: {exc}); the conversation stays on the retired generation with its session and "
                "native binding, and is refused until a later turn closes it") from exc
        with _lifecycle_lock:
            _drop_owner(agent, owner)
        logger.info("runtime %s: closed the replaced generation's session (session=%s); the live registration resumes "
                    "its native binding", owner.name, getattr(agent, "session_id", "") or "none")
    finally:
        with _lifecycle_lock:
            _retiring.discard(key)


def _close_replaced_session(owner: AgentRuntime, agent: Any) -> None:
    """Close the replaced owner's session for a handoff: a native runtime's ``close()`` failure propagates and leaves the
    session in its slot (``NativeRuntime.close_session`` is best effort, which suits a retirement nothing follows)."""
    from agent.native_runtime_host import NativeRuntime
    if not isinstance(owner, NativeRuntime):
        owner.close_session(agent)
        return
    session = owner.session(agent)
    if session is not None:
        session.close()
    setattr(agent, owner.session_attr, None)


def _replaced_by_successor(owner: AgentRuntime) -> bool:
    """Under the lifecycle lock: ``owner`` was retired and a distinct, unretired registration of the same runtime (name
    and api_mode) now serves the profile scope ``owner`` was registered in."""
    live = get_runtime(owner.name)
    return (owner in _retired and live is not None and live is not owner and live not in _retired
            and lower_key(live.name) == lower_key(owner.name) and live.api_mode == owner.api_mode
            and _registered_scope.get(live, "") == _registered_scope.get(owner))


def retired_view(agent: Any, runtime: AgentRuntime) -> bool:
    """A view of ``runtime`` serving ``agent`` is stale: its generation was retired and no longer owns this agent's
    session, so late callbacks of its closed session must not reach the conversation a replacement now serves. Reads
    without the lifecycle lock: plugin callbacks may run while an unload check holds it."""
    return runtime in _retired and getattr(agent, "_agent_runtime_ref", None) is not runtime


def unload_guard(runtime: AgentRuntime) -> UnloadGuard:
    """The veto the scoped-provider registrar attaches to a plugin runtime's ledger entry (no product names)."""
    return UnloadGuard(active_work=lambda: active_runtime_work(runtime), hold=lambda: _lifecycle_lock,
                       retire=lambda: _retired.add(runtime))
