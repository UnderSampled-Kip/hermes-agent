"""``/voice-model``: choose the call voice's provider, model, voice and speed, in ``/model``'s format.

    /voice-model [model|reset] [--provider name] [--voice name] [--speed x] [--global|--session] [--refresh]

Registered by the Matrix plugin as its own command (``ctx.register_command``). Parsed by ``/model``'s own parser
(``hermes_cli.model_switch.parse_model_switch_args``); ``--voice`` and ``--speed`` are this command's. Scope as /model:
this session by default (its calls, in this gateway process), ``--global`` saves to config.yaml. ``reset`` drops this
session's choice. ``--refresh`` re-reads the provider's voice list. Bare ``/voice-model`` asks provider → model →
voice with ``ask_choice`` (the clarify prompt on Matrix, the clarify panel in the CLI).

The four are the unified voice settings (``voice_backend``: each provider maps them onto its own fields), in
``platforms.matrix.extra``: ``rtc_voice_backend``, ``rtc_voice_model``, ``rtc_voice``, ``rtc_voice_speed``. Each call
reads them fresh: this session's choice, then ``MATRIX_RTC_VOICE_*`` env, then config.yaml. Unset means the provider's
own default (only a model, which a session needs to open, falls back to the provider's first). Provider-specific
settings pass through from ``rtc_voice_providers.<provider>.extra_session``.

Voice lists come from the providers' APIs and are cached the way /model caches provider model catalogs
(``hermes_cli.models.cached_fetch_api_models``: disk cache keyed by URL and credential, 1 h TTL, stale-while-revalidate,
a stale list when the provider cannot be reached, ``--refresh`` forces a fetch): Phonic's ``GET /v1/voices`` and the
ChatGPT account's list (``gpt_live_direct.voice_catalog``). Model lists are hardcoded: neither provider lists them by
API. A GPT-Live voice is sent per session; "account" leaves the account's own voice.
"""

from __future__ import annotations

import logging
import os
import shlex
from typing import Any, Optional

from . import voice_backend

logger = logging.getLogger(__name__)

ACCOUNT = "account"  # GPT-Live: no per-session voice, the ChatGPT account's own
PROVIDERS_KEY = "rtc_voice_providers"
USAGE = "/voice-model [model|reset] [--provider name] [--voice name] [--speed x] [--global|--session] [--refresh]"
_KEYS = {"provider": ("MATRIX_RTC_VOICE_BACKEND", "rtc_voice_backend"), "model": ("MATRIX_RTC_VOICE_MODEL", "rtc_voice_model"),
         "voice": ("MATRIX_RTC_VOICE", "rtc_voice"), "speed": ("MATRIX_RTC_VOICE_SPEED", "rtc_voice_speed")}
_session_choices: dict[str, dict] = {}  # session key -> {"provider", "model", "voice", "speed"} (this process only)


def _config_path():
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "config.yaml"


def _saved() -> dict:
    """The Matrix platform's extra keys as config.yaml holds them now."""
    from hermes_cli.config import read_user_config_raw
    try:
        config = read_user_config_raw(_config_path())
    except Exception:
        return {}
    return ((config.get("platforms") or {}).get("matrix") or {}).get("extra") or {}


def settings(config: Any = None, session_key: str = "") -> dict:
    """The voice a new call uses: {"provider", "model", "voice", "speed", "extra_session"}. This session's choice
    (its speed only if it chose one), else env, then config.yaml as it is now, then the gateway's startup config.
    Unset stays unset ("" or None: the provider's own default), except the model a session needs. ``extra_session``
    is config's passthrough for the provider as written (``voice_backend.extra_session`` checks it)."""
    saved, chosen = _saved(), _session_choices.get(session_key or "")
    started = {"provider": "voice_backend", "model": "voice_model", "voice": "voice"}
    out: dict[str, Any] = {}
    for field, (env, key) in _KEYS.items():
        value = os.environ.get(env) or saved.get(key) or (getattr(config, started.get(field, ""), "") if config else "")
        out[field] = chosen[field] if chosen and chosen.get(field) is not None else value
    out["provider"] = str(out["provider"] or voice_backend.DEFAULT_BACKEND).strip().lower()
    spec = voice_backend.PROVIDERS.get(out["provider"], {})
    out["model"] = str(out["model"] or spec.get("default_model", ""))
    out["voice"] = str(out["voice"] or "")
    speed = out["speed"]
    out["speed"] = float(speed) if speed not in ("", None) and "speed" in spec.get("unified", {}) else None
    out["extra_session"] = _extra(saved, out["provider"])
    return out


def _extra(saved: dict, provider: str) -> Any:
    """``rtc_voice_providers.<provider>.extra_session`` as config.yaml holds it (None when unset)."""
    providers = saved.get(PROVIDERS_KEY)
    entry = providers.get(provider) if isinstance(providers, dict) else None
    return entry.get("extra_session") if isinstance(entry, dict) else None


def voices(provider: str, refresh: bool = False) -> list[dict]:
    """The provider's voices ({id, label}) from its API through /model's catalog cache (``refresh``: fetch now)."""
    from hermes_cli.models import cached_fetch_api_models
    from . import gpt_live_direct, phonic
    catalog = {"phonic": phonic.voice_catalog, "gpt-live-direct": gpt_live_direct.voice_catalog}.get(provider)
    if catalog is None:
        return []
    url, key, fetch = catalog()
    ids = list(cached_fetch_api_models(key, url, fetch_models=fetch, force_refresh=refresh) or []) if url else []
    if provider == "gpt-live-direct":  # the account's own voice first; Codex's built-in list when none was ever read
        ids = [ACCOUNT, *(ids or gpt_live_direct.V3_VOICES)]
    return [{"id": v, "label": "the ChatGPT account's voice" if v == ACCOUNT else v} for v in ids]


def _save(provider: str, model: str, voice: str, speed: Optional[float]) -> bool:
    from hermes_cli.config import atomic_config_write, read_user_config_raw
    path = _config_path()
    try:
        config = read_user_config_raw(path)  # raw: never persist merged defaults
        extra = config.setdefault("platforms", {}).setdefault("matrix", {}).setdefault("extra", {})
        extra.update(rtc_voice_backend=provider, rtc_voice_model=model, rtc_voice=voice)
        if speed is not None:
            extra["rtc_voice_speed"] = speed
        atomic_config_write(path, config)
        return True
    except Exception as exc:
        logger.error("Matrix RTC: voice choice not saved: %s", exc)
        return False


def _pop(tokens: list[str], flag: str) -> tuple[Optional[str], Optional[str]]:
    """Take ``--flag value`` (or ``--flag=value``) out of ``tokens``: (value, error)."""
    for i, token in enumerate(tokens):
        if token == flag:
            if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                return None, f"{flag} needs a value."
            value = tokens[i + 1]
            del tokens[i:i + 2]
            return value, None
        if token.startswith(flag + "="):
            del tokens[i]
            return token.split("=", 1)[1], None
    return None, None


def _provider_of(model: str) -> str:
    return next((name for name, spec in voice_backend.PROVIDERS.items() if model in spec["models"]), "")


def apply(provider: str = "", model: str = "", voice: str = "", speed: Optional[str] = None, *,
          persist: bool = False, session_key: str = "", refresh: bool = False) -> str:
    """Validate a choice and apply it to this session (or, ``persist``, save it to config); the reply text."""
    now = settings(session_key=session_key)
    provider = (provider or _provider_of(model) or now["provider"]).strip().lower()
    spec = voice_backend.PROVIDERS.get(provider)
    if spec is None:
        return f"Unknown voice provider `{provider}`. Providers: {', '.join(voice_backend.PROVIDERS)}."
    if not spec["impl"]:
        return f"`{provider}` is listed but not available in this build."
    same = provider == now["provider"]
    model = model or (now["model"] if same else spec["default_model"])
    if model not in spec["models"]:
        return f"`{provider}` has no model `{model}`. Models: {', '.join(spec['models'])}."
    listed = voices(provider, refresh=refresh)
    voice = voice or (now["voice"] if same else "") or (ACCOUNT if provider == "gpt-live-direct" else "")
    if voice and listed and voice not in {v["id"] for v in listed}:
        return f"`{provider}` has no voice `{voice}`. Voices: {', '.join(v['id'] for v in listed)}."
    rate: Optional[float] = None
    if speed is not None:
        if "speed" not in spec["unified"]:
            return f"`{provider}` has no speed setting."
        try:
            rate = float(speed)
        except ValueError:
            return f"Speed must be a number, not `{speed}`."
        if not 0.5 <= rate <= 1.5:
            return "Speed must be between 0.5 and 1.5."
    try:  # a passthrough naming a field the choice sets is refused here too, not at the next call
        voice_backend.extra_session(provider, _extra(_saved(), provider))
    except voice_backend.VoiceOptionsError as exc:
        return str(exc)
    stored_voice = "" if voice == ACCOUNT else voice
    if persist:
        if not _save(provider, model, stored_voice, rate):
            return "The voice choice could not be saved to config.yaml."
        _session_choices.pop(session_key, None)  # the saved choice is now this session's too
        where = "Saved to config; calls use it from the next call."
    else:
        _session_choices[session_key] = {"provider": provider, "model": model, "voice": stored_voice, "speed": rate}
        where = "For this conversation's calls; add --global to save it."
    effective = settings(session_key=session_key)
    pace = f", speed {effective['speed']:g}" if effective["speed"] is not None else ""
    spoken = "the ChatGPT account's voice" if voice == ACCOUNT else (voice or "the provider's default")
    return f"Calls now use {provider} {model} ({spec['models'][model]}), voice {spoken}{pace}. {where}"


def command(raw_args: str = "", session_key: str = "") -> Optional[str]:
    """``/voice-model`` in ``/model``'s format; pickers when no target is given."""
    from hermes_cli.model_switch import parse_model_switch_args
    try:
        tokens = shlex.split(raw_args or "")
    except ValueError as exc:
        return f"{exc}. Usage: {USAGE}"
    voice, error = _pop(tokens, "--voice")
    speed, error2 = _pop(tokens, "--speed")
    if error or error2:
        return f"{error or error2} Usage: {USAGE}"
    request = parse_model_switch_args(" ".join(shlex.quote(t) for t in tokens))
    if request.errors or request.reasoning_effort or request.runtime or request.is_once:
        return f"Not a /voice-model form. Usage: {USAGE}"
    target = (request.target or "").strip()
    if target.lower() == "reset":
        if voice or speed or request.explicit_provider:
            return f"reset takes no other options. Usage: {USAGE}"
        _session_choices.pop(session_key, None)
        now = settings(session_key=session_key)
        return f"This conversation's calls are back to {now['provider']} {now['model']}, voice {_voice_text(now)}."
    persist = bool(request.is_global)
    if target or request.explicit_provider or voice or speed is not None:
        return apply(request.explicit_provider or "", target, voice or "", speed, persist=persist,
                     session_key=session_key, refresh=request.force_refresh)
    return _pick(persist, session_key, request.force_refresh)


def _voice_text(now: dict) -> str:
    if now["voice"]:
        return now["voice"]
    return "the ChatGPT account's voice" if now["provider"] == "gpt-live-direct" else "the provider's default"


def _pick(persist: bool, session_key: str, refresh: bool = False) -> Optional[str]:
    from hermes_cli.plugin_choices import ask_choice
    now = settings(session_key=session_key)
    current = f"Call voice now: {now['provider']} {now['model']}, voice {_voice_text(now)}."
    provider = ask_choice(f"{current} Provider?",
                          [{"value": name, "label": name if spec["impl"] else f"{name} (later)"}
                           for name, spec in voice_backend.PROVIDERS.items()])
    if not provider:
        return f"{current} Usage: {USAGE}"
    spec = voice_backend.PROVIDERS[provider]
    if not spec["impl"]:
        return f"`{provider}` is listed but not available in this build."
    model = ask_choice(f"{provider}: model?", [{"value": m, "label": f"{m} ({kind})"} for m, kind in spec["models"].items()])
    if not model:
        return f"Usage: {USAGE}"
    listed = voices(provider, refresh=refresh)
    voice = ask_choice(f"{provider} {model}: voice?", [{"value": v["id"], "label": v["label"]} for v in listed]) if listed else ""
    if listed and not voice:
        return f"Usage: {USAGE}"
    return apply(provider, model, voice, persist=persist, session_key=session_key)
