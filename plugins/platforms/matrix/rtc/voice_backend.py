"""The voice model's connection, behind one small interface this RTC layer owns.

A backend speaks the realtime concepts; the call service speaks only these. Kip's room session stays the one thread:
the voice model may think for itself, but what it delegates is a turn of that session, and what it says comes back
as transcripts. The consumer process carries the call's media only.

  MEDIA                                       "webrtc": the consumer's WebRTC peer talks to the model directly and the
                                              backend answers its SDP offer; "pcm": the backend holds the model's audio
                                              socket and the consumer relays the call's PCM through the gateway.
  open(instructions, memory, opening, offer)  start the session. ``instructions``: the voice model's session
                                              instructions (persona, voice style, standing rules). ``memory`` and
                                              ``opening``: Kip's call-start brief, as startup data (``startup_text``).
                                              Returns the SDP answer ("" for a pcm backend).
  events()                                    {"type": "transcript", "role", "text", "id"}, {"type": "delegation",
                                              "id", "text"}, {"type": "audio", "pcm"} (pcm backends), {"type": "error",
                                              "message"}, {"type": "closed", "reason"?}.
  commentary(delegation_id, text)             a delegation's result, voiced in the model's own words.
  thinking(text, delegation_id=None)          quiet context, never spoken by itself (delegation progress with an id).
  notify(text)                                something to bring up now (a text that arrived): the voice is woken at the
                                              next gap to respond to it (Phonic: a bare reply request; GPT-Live: the
                                              speakable channel, the moment left to the model).
  send_audio(pcm)                             caller audio, 24 kHz mono PCM16 (pcm backends).
  close()

The model decides when and how to open the call: the brief prepares it at the start and nothing pushes speech at
pickup. What a backend has no native field for raises ``Unsupported``; it is never emulated with prose.

Backends (``PROVIDERS``): ``phonic`` (Phonic speech-to-speech over its STS WebSocket, ``phonic``), ``gpt-live-direct``
(GPT-Live opened by the gateway with Hermes's own openai-codex login, ``gpt_live_direct``). Listed, not code:
``codex-app-server`` (Kip's own Codex thread as the realtime session: delegations become native turns).
"""

from __future__ import annotations

import importlib
from typing import Any, AsyncIterator, Optional, Protocol

DEFAULT_BACKEND = "phonic"

# provider -> its implementation (None: listed, not implemented), whether a model is a voice agent (its own LLM;
# Kip is its tool) or a voice model (Kip's delegate front end), the models, and the default model and voice.
PROVIDERS: dict[str, dict[str, Any]] = {
    "phonic": {
        "impl": "plugins.platforms.matrix.rtc.phonic:PhonicVoice",
        "models": {"phonic-1.1": "voice agent", "phonic-1": "voice agent"},
        # The voice and speed of the ``kip`` agent on Alex's Phonic account (read-only), as defaults.
        "default_model": "phonic-1.1", "default_voice": "stella", "default_speed": 1.2, "options": ("speed",),
    },
    "gpt-live-direct": {
        "impl": "plugins.platforms.matrix.rtc.gpt_live_direct:DirectGptLive",
        "models": {"gpt-live-1.1-codex": "voice model", "gpt-live-1-codex": "voice model"},
        "default_model": "gpt-live-1.1-codex", "default_voice": "",  # empty: the ChatGPT account's own voice
    },
    "codex-app-server": {"impl": None, "models": {}, "default_model": "", "default_voice": ""},
}
BACKENDS = {name: p["impl"] for name, p in PROVIDERS.items() if p["impl"]}


class Unsupported(RuntimeError):
    """The backend has no native field for this concept (never emulated with prose)."""


class VoiceBackend(Protocol):
    MEDIA: str
    async def open(self, instructions: str, memory: str = "", opening: str = "", offer_sdp: str = "") -> str: ...
    def events(self) -> AsyncIterator[dict]: ...
    async def commentary(self, delegation_id: str, text: str) -> None: ...
    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None: ...
    async def notify(self, text: str) -> None: ...
    async def send_audio(self, pcm: bytes) -> None: ...
    async def close(self) -> None: ...


def startup_text(memory: str, opening: str) -> str:
    """Kip's brief as the voice's startup data: his memory as he wrote it, then the opening as a labelled field.
    Shaped here only, for every backend."""
    parts = [memory.strip()] if memory and memory.strip() else []
    if opening and opening.strip():
        parts.append(f"suggested opening: {opening.strip()}")
    return "\n\n".join(parts)


def _impl(name: str) -> Any:
    module, _, attr = BACKENDS[name].partition(":")
    return getattr(importlib.import_module(module), attr)


def media(name: str) -> str:
    """The backend's media transport; ``KeyError`` for a backend this build does not have."""
    return _impl(name).MEDIA


def create(name: str, *, model: str = "", voice: str = "", speed: Optional[float] = None) -> Any:
    """A new session object of the backend ``name`` (its defaults where not given; options it lacks are not passed)."""
    spec = PROVIDERS[name]
    options = {"speed": speed or spec["default_speed"]} if "speed" in spec.get("options", ()) else {}
    return _impl(name)(model=model or spec["default_model"], voice=voice or spec["default_voice"], **options)
