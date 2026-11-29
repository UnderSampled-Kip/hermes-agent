"""The voice model's connection, behind one small interface this RTC layer owns.

A backend speaks the realtime concepts; the call service speaks only these. Kip's room session stays the one thread:
the voice model may think for itself, but what it delegates is a turn of that session, and what it says comes back
as transcripts. The consumer process carries the call's media only.

  MEDIA                                       "webrtc": the consumer's WebRTC peer talks to the model directly and the
                                              backend answers its SDP offer; "pcm": the backend holds the model's audio
                                              socket and the consumer relays the call's PCM through the gateway.
  open(instructions, memory, opening, offer, welcome, resume)
                                              start the session. ``instructions``: the voice model's session
                                              instructions: Hermes's session-start assembly for the ``voice``
                                              platform (``agent.system_prompt.build_spoken_system_prompt``:
                                              SOUL, memory, user profile, the voice hint). ``memory`` and
                                              ``opening``: Kip's call-start brief, as startup data (``startup_text``).
                                              ``welcome``: the call starts without Kip's brief (it failed or timed
                                              out), so the voice greets on its own (Phonic: its model-written
                                              welcome; GPT-Live opens by its instructions). ``resume``: not None
                                              when the caller dropped and came back to the same call, so this is
                                              the call's next voice session: the call so far (``resume_transcript``)
                                              replaces the opening, and the voice greets them back in its own words
                                              (Phonic: its model-written welcome). Returns the SDP answer ("" for a
                                              pcm backend).
  events()                                    {"type": "transcript", "role", "text", "id"}, {"type": "delegation",
                                              "id", "text", "spoken"?: the text is the caller's own words, not the
                                              voice's request}, {"type": "audio", "pcm"} (pcm backends), {"type": "error",
                                              "message"}, {"type": "closed", "reason"?}.
  commentary(delegation_id, text)             a delegation's result, voiced in the model's own words.
  thinking(text, delegation_id=None)          quiet context, never spoken by itself (delegation progress with an id).
  notify(text)                                something to bring up now (a text that arrived). ``NOTIFY_WAKES``: the
                                              voice is woken at the next gap to respond to it (Phonic: a bare reply
                                              request), so the text counts as handled; False (GPT-Live: the speakable
                                              channel only, nothing makes it respond) leaves the text unread for Kip.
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

# Voice settings follow Hermes's model-provider pattern. A setting that means the same thing on every provider is one
# unified key, which each backend maps onto its own native field (as ``agent.reasoning_effort`` is mapped per wire,
# ``agent/reasoning_effort.py``): ``rtc_voice_backend`` (provider), ``rtc_voice_model``, ``rtc_voice`` and
# ``rtc_voice_speed``, the ones /voice-model sets. Everything else is provider-specific and passes straight through,
# as ``providers.<name>.extra_body`` does for model providers: ``rtc_voice_providers.<provider>.extra_session``, merged
# into the native session config. The choices live in config.yaml; unset means the provider's own default.
#
# Per provider, structural facts only: its implementation (None: listed, not code), its models (neither Phonic nor
# Codex lists them by API: Phonic ``/v1/models`` is 404, Codex's realtime RPCs list voices, not models), the model a
# session needs to open at all, and:
#   unified  the unified settings it takes -> its native field (the backend writes it; unset stays unset)
#   owned    the native fields this design sets: the unified settings' fields, prompt/instructions, our tools, audio
#            format and the opener mechanics
# Precedence: an owned field is ours; ``extra_session`` may set anything else; an ``extra_session`` key naming an
# owned field is refused (``VoiceOptionsError``), never silently overridden either way.
PROVIDERS: dict[str, dict[str, Any]] = {
    "phonic": {
        "impl": "plugins.platforms.matrix.rtc.phonic:PhonicVoice",
        "models": {"phonic-1.1": "voice agent", "phonic-1": "voice agent"},
        "default_model": "phonic-1.1",
        "unified": {"model": "model", "voice": "voice_id", "speed": "audio_speed"},
        "owned": ("type", "model", "voice_id", "audio_speed", "system_prompt", "input_format", "output_format",
                  "tools", "generate_welcome_message", "welcome_message", "is_welcome_message_interruptible",
                  "no_input_poke_sec", "no_input_poke_text", "generate_no_input_poke_text"),
    },
    "gpt-live-direct": {
        "impl": "plugins.platforms.matrix.rtc.gpt_live_direct:DirectGptLive",
        "models": {"gpt-live-1.1-codex": "voice model", "gpt-live-1-codex": "voice model"},
        "default_model": "gpt-live-1.1-codex",
        "unified": {"model": "model", "voice": "audio.output.voice"},  # no speed field known on the V3 session
        "owned": ("model", "instructions", "delegation", "initial_items", "audio"),
    },
    "codex-app-server": {"impl": None, "models": {}, "default_model": "", "unified": {}, "owned": ()},
}
BACKENDS = {name: p["impl"] for name, p in PROVIDERS.items() if p["impl"]}


class Unsupported(RuntimeError):
    """The backend has no native field for this concept (never emulated with prose)."""


class VoiceOptionsError(ValueError):
    """An ``extra_session`` key names a session field this design owns, or is not a mapping."""


def extra_session(name: str, configured: Any = None) -> dict:
    """The provider's passthrough as config gives it (a null value: left out), checked: a mapping with no field this
    design owns."""
    where = f"rtc_voice_providers.{name}.extra_session"
    if configured is not None and not isinstance(configured, dict):
        raise VoiceOptionsError(f"{where} must be a mapping of {name} session fields")
    merged = dict(configured or {})
    owned = sorted(set(merged) & set(PROVIDERS[name]["owned"]))
    if owned:
        raise VoiceOptionsError(
            f"{where} sets {', '.join(owned)}, which Hermes owns for {name} calls (model, voice and speed are set "
            f"with /voice-model or rtc_voice_model / rtc_voice / rtc_voice_speed; the rest is the call design's). "
            f"Remove {'it' if len(owned) == 1 else 'them'} from {where}.")
    return {k: v for k, v in merged.items() if v is not None}


class VoiceBackend(Protocol):
    MEDIA: str
    NOTIFY_WAKES: bool
    async def open(self, instructions: str, memory: str = "", opening: str = "", offer_sdp: str = "",
                   welcome: bool = False, resume: Optional[str] = None) -> str: ...
    def events(self) -> AsyncIterator[dict]: ...
    async def commentary(self, delegation_id: str, text: str) -> None: ...
    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None: ...
    async def notify(self, text: str) -> None: ...
    async def send_audio(self, pcm: bytes) -> None: ...
    async def close(self) -> None: ...


RESUMED = "call: resumed (the caller's line dropped and they just came back to this same call)"
RESUME_LINES = 30  # the call so far, as the next voice session gets it: its most recent lines,
RESUME_CHARS = 4000  # at most this much in all,
RESUME_LINE_CHARS = 500  # each line cut to this


def resume_transcript(said: list) -> str:
    """The call so far for a resumed voice session: the most recent (role, text) lines, bounded, oldest first."""
    from speech.synthesis.text_normalize import strip_emoji
    lines, total = [], 0
    for role, text in reversed(list(said)[-RESUME_LINES:]):
        text = " ".join(strip_emoji(str(text)).split())
        if len(text) > RESUME_LINE_CHARS:
            text = text[:RESUME_LINE_CHARS - 1] + "\u2026"
        if not text:
            continue
        line = f"{'you' if role == 'assistant' else 'caller'}: {text}"
        if total + len(line) > RESUME_CHARS:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(reversed(lines))


def startup_text(memory: str, opening: str, missing: bool = False, resume: Optional[str] = None) -> str:
    """Kip's brief as the voice's startup data: his memory as he wrote it, then the opening as a labelled field, and
    ``brief: missing`` when the brief did not come (it failed or timed out), which the voice hint acts on. Shaped
    here only, for every backend. A resumed call (``resume`` not None: the call so far) keeps the memory, never the
    opening (it was already said), and says it resumed: ``call: resumed``, then ``the call so far:``; the transcript
    stands in for a missing brief."""
    from speech.synthesis.text_normalize import strip_emoji  # nothing the voice reads should model emoji for it
    memory, opening = strip_emoji(memory), strip_emoji(opening)
    parts = [memory.strip()] if memory and memory.strip() else []
    if resume is not None:
        parts.append(RESUMED)
        if resume.strip():
            parts.append(f"the call so far:\n{resume.strip()}")
        elif missing:
            parts.append("brief: missing")
        return "\n\n".join(parts)
    if opening and opening.strip():
        parts.append(f"suggested opening: {opening.strip()}")
    if missing:
        parts.append("brief: missing")
    return "\n\n".join(parts)


def _impl(name: str) -> Any:
    module, _, attr = BACKENDS[name].partition(":")
    return getattr(importlib.import_module(module), attr)


def media(name: str) -> str:
    """The backend's media transport; ``KeyError`` for a backend this build does not have."""
    return _impl(name).MEDIA


def create(name: str, *, model: str = "", voice: str = "", speed: Optional[float] = None,
           extra: Optional[dict] = None) -> Any:
    """A new session object of the backend ``name``: the unified settings as configured (a model the session needs
    where none is; anything else unset is left to the provider; a setting it has no field for is left out) and its
    checked passthrough (``extra``: config's ``extra_session``)."""
    spec = PROVIDERS[name]
    kwargs = {"model": model or spec["default_model"], "voice": voice, "extra_session": extra_session(name, extra)}
    if "speed" in spec["unified"]:
        kwargs["speed"] = speed
    return _impl(name)(**kwargs)
