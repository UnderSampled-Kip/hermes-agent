"""``/voice-model``: choose the call voice's provider, model and voice (modelled on ``/model``).

Registered by the Matrix plugin as its own command (``ctx.register_command``). Bare ``/voice-model`` asks provider →
model → voice with ``ask_choice`` (the clarify prompt on Matrix, the clarify panel in the CLI); typed:
``/voice-model <provider> [<model> [<voice> [<speed>]]]``. The choice is saved to config.yaml
(``platforms.matrix.extra.rtc_voice_backend`` / ``rtc_voice_model`` / ``rtc_voice`` / ``rtc_voice_speed``) and read
fresh by the call service at each call, so it applies from the next call. ``MATRIX_RTC_VOICE_*`` env values win.

Voices come from the provider: Phonic's ``GET /v1/voices``; GPT-Live's the ChatGPT account's list, read-only
(``gpt_live_direct.account_voices``). A GPT-Live voice is sent per session; "account" leaves the account's own voice.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from typing import Any, Optional

from . import voice_backend

logger = logging.getLogger(__name__)

PHONIC_VOICES_URL = "https://api.phonic.ai/v1/voices"
ACCOUNT = "account"  # GPT-Live: no per-session voice, the ChatGPT account's own
_CACHE_S = 3600.0
_voice_cache: dict[str, tuple[float, list[dict]]] = {}
_KEYS = {"provider": ("MATRIX_RTC_VOICE_BACKEND", "rtc_voice_backend"), "model": ("MATRIX_RTC_VOICE_MODEL", "rtc_voice_model"),
         "voice": ("MATRIX_RTC_VOICE", "rtc_voice"), "speed": ("MATRIX_RTC_VOICE_SPEED", "rtc_voice_speed")}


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


def settings(config: Any = None) -> dict:
    """The voice a new call uses: env, then config.yaml as it is now, then the gateway's startup config, then the
    provider's defaults. {"provider", "model", "voice", "speed"}."""
    saved, out = _saved(), {}
    for field, (env, key) in _KEYS.items():
        start = getattr(config, {"provider": "voice_backend", "model": "voice_model", "voice": "voice", "speed": "voice_speed"}[field], "") if config else ""
        out[field] = os.environ.get(env) or saved.get(key) or start or ""
    out["provider"] = str(out["provider"] or voice_backend.DEFAULT_BACKEND).strip().lower()
    spec = voice_backend.PROVIDERS.get(out["provider"], {})
    out["model"] = str(out["model"] or spec.get("default_model", ""))
    out["voice"] = str(out["voice"] or spec.get("default_voice", ""))
    out["speed"] = float(out["speed"] or spec.get("default_speed") or 1.0)
    return out


def _phonic_voices() -> list[dict]:
    from agent.secret_scope import get_secret_str
    key = get_secret_str("PHONIC_API_KEY")
    if not key:
        return []
    request = urllib.request.Request(PHONIC_VOICES_URL, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=15) as response:
        voices = json.load(response).get("voices") or []
    return [{"id": str(v["id"]), "label": str(v.get("name") or v["id"])} for v in voices if isinstance(v, dict) and v.get("id")]


def _gpt_live_voices() -> list[dict]:
    from .gpt_live_direct import account_voices
    listed = account_voices()
    current = f" (now {listed['selected']})" if listed["selected"] else ""
    return [{"id": ACCOUNT, "label": f"the ChatGPT account's voice{current}"}, *listed["voices"]]


def voices(provider: str) -> list[dict]:
    """The provider's voices ({id, label}) from its API, cached for an hour."""
    cached = _voice_cache.get(provider)
    if cached and time.monotonic() - cached[0] < _CACHE_S:
        return cached[1]
    lister = {"phonic": _phonic_voices, "gpt-live-direct": _gpt_live_voices}.get(provider)
    try:
        listed = lister() if lister else []
    except Exception as exc:
        logger.warning("Matrix RTC: %s voices not listed: %s", provider, type(exc).__name__)
        return cached[1] if cached else []
    _voice_cache[provider] = (time.monotonic(), listed)
    return listed


def _save(choice: dict) -> bool:
    from hermes_cli.config import atomic_config_write, read_user_config_raw
    path = _config_path()
    try:
        config = read_user_config_raw(path)  # raw: never persist merged defaults
        extra = config.setdefault("platforms", {}).setdefault("matrix", {}).setdefault("extra", {})
        extra.update({_KEYS[f][1]: choice[f] for f in ("provider", "model", "voice")})
        if choice.get("speed") is not None:
            extra["rtc_voice_speed"] = choice["speed"]
        atomic_config_write(path, config)
        return True
    except Exception as exc:
        logger.error("Matrix RTC: voice choice not saved: %s", exc)
        return False


def apply(provider: str, model: str = "", voice: str = "", speed: str = "") -> str:
    """Validate and save a choice; the reply text."""
    provider = provider.strip().lower()
    spec = voice_backend.PROVIDERS.get(provider)
    if spec is None:
        return f"Unknown voice provider `{provider}`. Providers: {', '.join(voice_backend.PROVIDERS)}."
    if not spec["impl"]:
        return f"`{provider}` is listed but not available in this build."
    model = model or spec["default_model"]
    if model not in spec["models"]:
        return f"`{provider}` has no model `{model}`. Models: {', '.join(spec['models'])}."
    listed = voices(provider)
    voice = voice or spec["default_voice"] or (ACCOUNT if provider == "gpt-live-direct" else "")
    if listed and voice not in {v["id"] for v in listed}:
        return f"`{provider}` has no voice `{voice}`. Voices: {', '.join(v['id'] for v in listed)}."
    rate: Optional[float] = None
    if speed:
        if "speed" not in spec.get("options", ()):
            return f"`{provider}` has no speed setting."
        try:
            rate = float(speed)
        except ValueError:
            return f"Speed must be a number, not `{speed}`."
        if not 0.5 <= rate <= 1.5:
            return "Speed must be between 0.5 and 1.5."
    if not _save({"provider": provider, "model": model, "voice": "" if voice == ACCOUNT else voice, "speed": rate}):
        return "The voice choice could not be saved to config.yaml."
    now = settings()
    spoken = "the ChatGPT account's voice" if voice == ACCOUNT else voice
    pace = f", speed {now['speed']:g}" if "speed" in spec.get("options", ()) else ""
    return (f"Calls now use {provider} {model} ({spec['models'][model]}), voice {spoken}{pace}. "
            "Saved to config; applies from the next call.")


def command(raw_args: str = "") -> Optional[str]:
    """``/voice-model [provider [model [voice [speed]]]]``: the typed form, or pickers through ``ask_choice``."""
    tokens = raw_args.split()
    if tokens:
        return apply(*tokens[:4])
    from hermes_cli.plugin_choices import ask_choice
    now = settings()
    typed = "Type `/voice-model <provider> [<model> [<voice> [<speed>]]]`."
    provider = ask_choice(
        f"Call voice now: {now['provider']} {now['model']}, voice {now['voice'] or ACCOUNT}. Provider?",
        [{"value": name, "label": name if spec["impl"] else f"{name} (later)"}
         for name, spec in voice_backend.PROVIDERS.items()])
    if not provider:
        return f"Call voice: {now['provider']} {now['model']}, voice {now['voice'] or ACCOUNT}. {typed}"
    spec = voice_backend.PROVIDERS[provider]
    if not spec["impl"]:
        return f"`{provider}` is listed but not available in this build."
    model = ask_choice(f"{provider}: model?", [{"value": m, "label": f"{m} ({kind})"} for m, kind in spec["models"].items()])
    if not model:
        return typed
    listed = voices(provider)
    voice = ask_choice(f"{provider} {model}: voice?", [{"value": v["id"], "label": v["label"]} for v in listed]) if listed else ""
    if listed and not voice:
        return typed
    return apply(provider, model, voice)
