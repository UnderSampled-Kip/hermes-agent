"""The voice model's connection, behind one small interface this RTC layer owns.

A backend speaks the realtime concepts; the call service speaks only these. Kip's room session stays the one thread:
the voice model may think for itself, but what it delegates is a turn of that session, and what it says comes back
as transcripts. The consumer process carries the call's media only.

  create_call(offer_sdp, instructions, memory)   open the session for the consumer's WebRTC offer; the SDP answer.
                                                  ``instructions`` is the voice model's session instructions (persona
                                                  and voice style live there); ``memory`` the call-start memory Kip
                                                  wrote for this call ("" for none), as the backend's startup context.
  connect_sideband()                              the session's event and control channel.
  events()                                        {"type": "transcript", "role", "text", "id"}, {"type": "delegation",
                                                  "id", "text"}, {"type": "started"}, {"type": "error", "message"},
                                                  {"type": "closed"}.
  commentary(delegation_id, text)                 a delegation's result, voiced in the model's own words.
  thinking(text, delegation_id=None)              quiet context (delegation progress when an id is given).
  opening(text)                                   the opening Kip wrote, said as the call connects (either way:
                                                  the one who picks up speaks first).
  instructions_append(text)                       guidance on wording or behaviour mid-session.
  close()

What a backend has no native field for raises ``Unsupported``; it is never emulated with prose.

Backends:
* ``gpt-live-direct`` (``gpt_live_direct``): GPT-Live opened by the gateway with Hermes's own openai-codex login.
* Future, not code: the Codex app-server as designed (when Kip's core runs on the Codex runtime its realtime thread is
  Kip's own session thread: delegations become native turns, no fence, no relay); Phonic.
"""

from __future__ import annotations

import importlib
from typing import Any, AsyncIterator, Optional, Protocol

DEFAULT_BACKEND = "gpt-live-direct"
BACKENDS = {"gpt-live-direct": "plugins.platforms.matrix.rtc.gpt_live_direct:DirectGptLive"}


class Unsupported(RuntimeError):
    """The backend has no native field for this concept (never emulated with prose)."""


class VoiceBackend(Protocol):
    async def create_call(self, offer_sdp: str, instructions: str, memory: str = "") -> str: ...
    async def connect_sideband(self) -> None: ...
    def events(self) -> AsyncIterator[dict]: ...
    async def commentary(self, delegation_id: str, text: str) -> None: ...
    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None: ...
    async def opening(self, text: str) -> None: ...
    async def instructions_append(self, text: str) -> None: ...
    async def close(self) -> None: ...


def create(name: str) -> Any:
    """A new session object of the backend ``name``; ``KeyError`` for a backend this build does not have."""
    module, _, attr = BACKENDS[name].partition(":")
    return getattr(importlib.import_module(module), attr)()
