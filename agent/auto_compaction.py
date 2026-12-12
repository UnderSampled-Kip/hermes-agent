"""Automatic compaction policy shared by host triggers, native launches and status.

Native sessions remain authoritative: a Hermes trigger requests their compactor,
never substitutes a summary of the host's transcript mirror.
"""
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)
# Deprecated configuration identifiers (config migration only): ``compression.codex_app_server_auto`` selected the
# Codex runtime's mode before ``compression.auto``; it still applies to that runtime id, and the legacy agent
# attribute ``codex_app_server_auto_compaction`` mirrors the resolved mode for older hosts.
_LEGACY_AUTO_KEY, _LEGACY_AUTO_RUNTIME = "codex_app_server_auto", "codex_app_server"


def _runtime(api_mode: str):
    """The external runtime registered for ``api_mode`` (None for ordinary Hermes transports)."""
    from agent.agent_runtime import get_runtime
    runtime = get_runtime(api_mode) if api_mode else None
    return runtime if runtime is not None and runtime.api_mode else None


@dataclass(frozen=True)
class AutoCompactionPolicy:
    mode: str
    token_limit: int | None = None
    source: str = "runtime default"
    api_mode: str = ""


@dataclass(frozen=True)
class CompactionReadback:
    """Auto-compaction settings a native runtime itself reported for this conversation (never a Hermes guess).
    ``enabled``/``threshold``/``window``: the runtime's own effective answer (None: not reported); ``config_limit``:
    a token limit read back from the runtime's own configuration (its config files, not Hermes'). ``default``: the
    runtime's default threshold derived by its plugin from a version-matched source rule the runtime does not report,
    with ``default_source`` naming that derivation (shown only when nothing above answers)."""
    enabled: bool | None = None
    threshold: int | None = None
    window: int | None = None
    config_limit: int | None = None
    default: int | None = None
    default_source: str | None = None


def resolve_policy(cfg: dict, api_mode: str) -> AutoCompactionPolicy:
    selected = cfg.get("auto")
    # YAML 1.1 loaders parse an unquoted off scalar as False. Keep the
    # documented spelling usable while rejecting other boolean values below.
    if selected is False:
        selected = "off"
    source = "compression.auto"
    if selected is None:
        legacy = cfg.get(_LEGACY_AUTO_KEY)
        if api_mode == _LEGACY_AUTO_RUNTIME and legacy:
            logger.warning("compression.%s is deprecated; use compression.auto", _LEGACY_AUTO_KEY)
            selected, source = legacy, f"compression.{_LEGACY_AUTO_KEY} (deprecated)"
            if str(selected).lower() not in {"native", "hermes", "off"}:
                logger.warning("Invalid deprecated compaction mode; using native")
                selected = "native"
        else:
            selected, source = ("native" if _runtime(api_mode) is not None else "hermes"), "runtime default"
    mode = str(selected).strip().lower()
    if mode not in {"native", "hermes", "off"}:
        raise ValueError("compression.auto must be native, hermes or off")
    raw = cfg.get("threshold_tokens")
    limit = None
    runtime = _runtime(api_mode)
    if raw is not None and runtime is None:
        # Ordinary Hermes keeps upstream's lenient cap (agent_init._positive_int): a non-positive or unparsable
        # value means the ratio-only threshold, never a refused config.
        try:
            limit = int(raw)
        except (TypeError, ValueError):
            limit = None
        limit = limit if limit is not None and limit > 0 else None
    elif raw is not None:
        if isinstance(raw, bool) or not str(raw).isdigit() or int(raw) <= 0:
            raise ValueError("compression.threshold_tokens must be a positive integer or null")
        limit = int(raw)
    policy = AutoCompactionPolicy(mode, limit, source, api_mode)
    error = runtime.compaction_policy_error(policy) if runtime is not None else None
    if error:
        raise ValueError(error)
    return policy


def policy_for(agent, api_mode: str | None = None) -> AutoCompactionPolicy:
    """Resolve the stored policy for the current route or a proposed runtime switch."""
    policy = getattr(agent, "auto_compaction_policy", None)
    mode = api_mode if api_mode is not None else getattr(agent, "api_mode", "")
    if isinstance(policy, AutoCompactionPolicy):
        if policy.api_mode == mode:
            return policy
        cfg = {"threshold_tokens": policy.token_limit}
        if policy.source == "compression.auto":
            cfg["auto"] = policy.mode
        elif policy.source.startswith(f"compression.{_LEGACY_AUTO_KEY}"):
            cfg[_LEGACY_AUTO_KEY] = policy.mode
        return resolve_policy(cfg, mode)
    # Hosts/plugins created before this policy seam still carry the legacy attribute.
    legacy = getattr(agent, "codex_app_server_auto_compaction", None)
    return resolve_policy({_LEGACY_AUTO_KEY: legacy}, mode)


def policy_for_switch(agent, api_mode: str) -> AutoCompactionPolicy:
    """Validate a proposed runtime transition and make failure actionable before mutation."""
    try:
        return policy_for(agent, api_mode)
    except ValueError as exc:
        source_mode = getattr(agent, "api_mode", "unknown")
        raise ValueError(
            f"Cannot switch from {source_mode} to {api_mode}: the current auto-compaction policy "
            f"is incompatible ({exc}). Choose a compatible compression.auto mode/threshold_tokens "
            "in config, then retry /model."
        ) from exc


def host_auto_enabled(agent) -> bool:
    return policy_for(agent).mode == "hermes"


@dataclass(frozen=True)
class ManualCompaction:
    """How a manual ``/compress`` compacts a conversation under its CONFIGURED compaction. The route's compactor is the
    engine: ``"hermes"`` (the configured Hermes compressor or context engine of an ordinary route) or ``"native"`` (the
    runtime's own compactor on its authoritative session; a transcript-mirror summary would not shrink it).
    ``compression.auto`` only schedules automatic passes (native, hermes or off) and never forbids a manual one.
    ``refusal``: why the configured compaction cannot run (nothing is attempted, no other engine is substituted)."""
    engine: str
    policy: AutoCompactionPolicy | None = None
    refusal: str | None = None


def manual_compaction(cfg: dict, api_mode: str) -> ManualCompaction:
    """The configured manual compaction of a conversation on ``api_mode`` (``cfg``: its ``compression`` block)."""
    runtime = _runtime(api_mode)
    if runtime is None:  # ordinary route: its existing manual path resolves the configured compressor/engine
        return ManualCompaction("hermes")
    label = runtime.display_name or runtime.name
    try:
        policy = resolve_policy(cfg or {}, api_mode)
    except ValueError as exc:
        return ManualCompaction("native", refusal=(
            f"the compression settings in config.yaml are invalid for {label} ({exc}). Fix them, then run /compress "
            "again"))
    if not runtime.supports_manual_compaction:
        return ManualCompaction("native", policy, refusal=f"{label} doesn't support manual compaction")
    return ManualCompaction("native", policy)


def status_line(agent) -> str | None:
    """Report the active runtime's limit without inventing native limits."""
    from agent.i18n import t
    policy = policy_for(agent)
    mode = getattr(agent, "api_mode", "")
    if policy.mode == "hermes":
        return None
    if policy.mode == "off":
        key = "legacy_off" if policy.source.startswith(f"compression.{_LEGACY_AUTO_KEY}") else "off"
        return t(f"compression.auto.{key}")
    runtime = _runtime(mode)
    ordinary = runtime is None
    label = "Hermes" if ordinary else (runtime.display_name or runtime.name)
    limit, source = policy.token_limit, "compression.threshold_tokens"
    if ordinary:
        # Native means this runtime's own compactor. Ordinary Hermes uses the
        # ContextCompressor, whose effective threshold includes model/window caps.
        compressor = getattr(agent, "context_compressor", None)
        limit = getattr(compressor, "threshold_tokens", None)
        source = "Hermes compressor"
        if limit is not None:
            return t("compression.auto.hermes_limit", tokens=f"{limit:,}", source=source)
        return t("compression.auto.native_unknown", runtime=label)
    readback = _readback(runtime, agent)
    if readback.enabled is False:
        return t("compression.auto.native_reported_off", runtime=label)
    if readback.threshold is not None:
        window = f"{readback.window:,}" if readback.window else "?"
        return t("compression.auto.native_reported", runtime=label, tokens=f"{readback.threshold:,}", window=window)
    if limit is None and readback.config_limit is not None:
        # The runtime read its own configuration back (a launch config this conversation did not override).
        limit, source = readback.config_limit, f"{label} config"
    elif limit is None:
        limit, source = runtime.native_compaction_limit(policy)
        if source == "disabled":
            return t("compression.auto.native_disabled", runtime=label)
    if limit is None and readback.default is not None and readback.default_source:
        return t("compression.auto.native_default_derived", runtime=label, tokens=f"{readback.default:,}",
                 source=readback.default_source)
    if limit is None:
        if readback.window:
            return t("compression.auto.native_unknown_window", runtime=label, window=f"{readback.window:,}")
        return t("compression.auto.native_unknown", runtime=label)
    key = "native_window" if runtime.compaction_limit_is_window else "native_limit"
    return t(f"compression.auto.{key}", runtime=label, tokens=f"{limit:,}", source=source)


def native_window(agent) -> tuple[str, int | None] | None:
    """``(runtime label, usable context window)`` the conversation's native runtime reported for the model it runs
    now (``CompactionReadback.window``; None: not reported), or None for an ordinary Hermes route, whose window stays
    Hermes' model metadata. Read-only; the readback may read the runtime's own files: call off the event loop."""
    runtime = _runtime(getattr(agent, "api_mode", ""))
    if runtime is None:
        return None
    window = _readback(runtime, agent).window
    return runtime.display_name or runtime.name, window if type(window) is int and window > 0 else None


def _readback(runtime, agent) -> CompactionReadback:
    """The runtime's own report through its host view; an empty readback when it has none."""
    from agent.native_runtime_host import NativeHost, NativeRuntime
    if not isinstance(runtime, NativeRuntime):
        return CompactionReadback()
    try:
        readback = runtime.compaction_readback(NativeHost(agent, runtime))
    except Exception:
        logger.debug("%s compaction readback failed", runtime.name, exc_info=True)
        return CompactionReadback()
    return readback if isinstance(readback, CompactionReadback) else CompactionReadback()
