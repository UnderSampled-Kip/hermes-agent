"""GPT-Live direct (``voice_backend`` ``gpt-live-direct``): the voice model's session, opened by the gateway itself
with Hermes's own openai-codex login.

The control plane lives here, in the gateway, so the subscription credential never leaves it: the consumer (media
only) makes a WebRTC offer, this creates the call and answers it, then holds the call's sideband for events and
context. Reference: openai/codex ``codex-api`` realtime call + "frameless bidi" (V3) sideband protocol.

  create call   POST {codex base}/realtime/calls?intent=quicksilver&architecture=avas  {"sdp", "session"} -> SDP
                answer; the call id from ``Location``. Headers: Hermes's Codex identity and account headers
                (``codex_cloudflare_headers``), the bearer, ``openai-alpha: quicksilver=v2``, ``x-session-id``.
  sideband      wss://api.openai.com/v1/live/<call id>, same headers.

The interface concepts map onto V3 events. Evidence: openai/codex at e8fb104cd6 (fetched 2026-11-25).
V3 has two context channels, ``speakable`` and ``commentary`` (``codex-api/src/endpoint/realtime_websocket/
protocol.rs:29-35``); an omitted one is speakable (``core/src/realtime_conversation.rs:3324``).
  - speakable: the model speaks about it. Codex sends its backend's output there by default (``CodexResponseHandoffMode``
    defaults to ``Thinking``, which writes no channel: ``realtime_conversation.rs:3251``), its final answers with BEM
    tags (``:3253-3258``) and ``appendSpeech`` (``:3343``). How it is spoken is the model's instructions: Codex's tell it
    to "Briefly tell the user the key takeaway ... without repeating visible content" (``prompts/templates/realtime/
    backend_prompt.md:48``). Nothing guarantees a paraphrase; the instructions ask for one.
  - commentary: quiet. Codex sends its quiet ``[STATUS]`` lines there, setting it explicitly because an omitted channel
    would be spoken (``realtime_conversation.rs:3319-3327``).
So:
  open          the call (with the session JSON) then the sideband; Kip's brief (``voice_backend.startup_text``) is
                one developer-role message in ``initial_items``.
  commentary    ``delegation.context.append`` on ``speakable``: Kip's answer, which the voice tells the caller.
  thinking      ``session.context.append`` / ``delegation.context.append`` on ``commentary``: quiet.
  notify        ``session.context.append`` on ``speakable`` (Codex's own ``appendSpeech`` on V3): a text that arrived,
                as context the voice can bring up. It does not wake the voice (``NOTIFY_WAKES``): see below.
  voice         optional per session: ``session.audio.output.voice``, the field Codex sent on this same call until
                e2c31f625a (#63810, 2026-11-25) moved its own voice choice to the ChatGPT account preference. Unset,
                the account's voice applies; this backend never writes the account setting.
V3 has no response request with client delegation. Live 2026-11-28 (fixture calls, real GPT-Live): ``response.create``
is refused ("response.create requires a session with Responses delegation."), and the voice spoke only after caller
audio or a delegation's result: never first on a quiet line (no opening, even with a suggested one) and never about a
speakable text by itself. So a text is not counted as handled when it is given (``NOTIFY_WAKES = False``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncIterator, Callable, Optional

from .voice_backend import Unsupported, startup_text

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-live-1.1-codex"
SIDEBAND_URL = "wss://api.openai.com/v1/live/{call_id}"
CONTEXT_CHUNK_BYTES = 500
OPEN_TIMEOUT_S = 20.0  # creating the call and joining its sideband; the consumer's media waits on it
# GPT-Live's documented way to open a conversation: greeting *instructions* in a developer startup message (the public
# API's ``session.input``; on this route the V3 session's ``initial_items``), with input audio kept flowing, which
# the consumer's track already does (silence-padded 20 ms frames). A labelled "suggested opening" alone never made
# the voice speak first (2026-11-28, run S3). The docs promise no greeting: this asks, a live call shows.
GREET_FIRST = ("Speak first: greet the caller now, before they say anything{how}. If they speak first, answer them "
               "instead.")


# The call's prepared opening (``matrix_call`` start/answer), said once a fresh call's voice session and media are up:
# the gateway's own cue on ``speakable`` with the line as data, shaped like the one that made the voice speak on a quiet
# line (2026-12-01 fixture: "Tell the user the following verified result: ...", speech ~0.7 s later). Approved
# 2026-12-01 in place of asking for it at startup (``GREET_FIRST``), which the voice did not reliably follow.
OPENING_CUE = "Tell the user the following now, as your opening line on this call: {line}"


class DirectLiveError(RuntimeError):
    """The call could not be created or kept (never carries a credential or a header)."""


def _chunks(text: str) -> list[str]:
    """``text`` in pieces of at most ``CONTEXT_CHUNK_BYTES`` UTF-8 bytes, split on character boundaries."""
    out, current, size = [], [], 0
    for ch in text:
        n = len(ch.encode())
        if size + n > CONTEXT_CHUNK_BYTES and current:
            out.append("".join(current))
            current, size = [], 0
        current.append(ch)
        size += n
    if current:
        out.append("".join(current))
    return out or [""]


def _content(text: str) -> list[dict]:
    return [{"type": "input_text", "text": text}]


# The ChatGPT account's voice list as read on 2026-11-28 (``GET backend-api/settings/voices?voice_mode=wingman``, the
# order it gives): used only when that list (``voice_catalog``) cannot be read and nothing is cached. It replaced
# Codex's hardcoded V3 list (openai/codex e8fb104cd6, codex-rs/protocol/src/protocol.rs:377-403), which had drifted from
# the account's: spruce, arbor, sol, marin, porto and selva were gone; orbit, glimmer, faro, tonada, fathom and arrullo
# were new.
V3_VOICES = ("juniper", "maple", "ember", "bubbie", "breeze", "cove", "orbit", "glimmer", "faro", "tonada", "rio",
             "viola", "vale", "fathom", "rivage", "aube", "sonna", "miko", "neer", "leher", "himari", "rindo", "haetsal",
             "hanul", "arrullo", "tinta")


def session_json(instructions: str, startup: str = "", model: str = DEFAULT_MODEL, voice: str = "",
                 extra_session: Optional[dict] = None) -> dict:
    """The V3 session: instructions, client delegation, Kip's brief as a developer-role startup item, and a voice when
    one was chosen (else the account's), with the passthrough ``rtc_voice_providers.gpt-live-direct.extra_session``
    (already checked: none of it is ours)."""
    session: dict[str, Any] = {"model": model, "instructions": instructions, "delegation": {"type": "client"}}
    session.update(extra_session or {})
    if voice:
        session["audio"] = {"output": {"voice": voice}}
    if startup:
        session["initial_items"] = [{"type": "message", "role": "developer", "content": _content(startup)}]
    return session


def _call_id(location: str) -> str:
    for segment in reversed(location.split("?", 1)[0].split("/")):
        if (segment.startswith("rtc_") and len(segment) > 4) or (len(segment) == 36 and segment.count("-") == 4):
            return segment
    return ""


def _hermes_codex_credentials() -> dict:
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    return resolve_codex_runtime_credentials()


def voice_catalog() -> tuple[str, str, Callable[[], list[str]]]:
    """The ChatGPT account's voice list as Codex reads it (``GET backend-api/settings/voices``,
    ``codex-rs/backend-client/src/client.rs:564``), read-only: (its URL, the login it is read with, a fetch returning
    the voice ids, or [] when it cannot be read). ``voice_choice`` caches it the way /model caches provider catalogs."""
    import urllib.request
    try:
        creds = _hermes_codex_credentials()
    except Exception as exc:
        logger.info("GPT-Live voices: no openai-codex login (%s)", type(exc).__name__)
        return "", "", lambda: []
    token, base = str(creds.get("api_key") or ""), str(creds.get("base_url") or "").rstrip("/")
    root = base[: base.index("/backend-api")] if "/backend-api" in base else base
    url = f"{root}/backend-api/settings/voices?voice_mode=wingman"

    def fetch() -> list[str]:
        from agent.codex_headers import codex_cloudflare_headers
        request = urllib.request.Request(url, headers={**codex_cloudflare_headers(token, base_url=base),
                                                       "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                data = json.load(response)
        except Exception as exc:
            logger.info("GPT-Live account voices not read (%s)", type(exc).__name__)
            return []
        return [str(v["voice"]) for v in data.get("voices") or () if isinstance(v, dict) and v.get("voice")]
    return url, token, fetch


def normalize(event: dict) -> Optional[dict]:
    """A V3 sideband event as the interface's event, or None (audio rides the WebRTC track)."""
    kind = event.get("type")
    if kind in {"session.started", "session.updated"}:
        return {"type": "started"}
    # The caller's speech as the sideband first shows it (its transcription, as it is added): no audio-level signal
    # reaches the gateway on this path, so this is the earliest sign the caller is already talking.
    if kind == "input_transcript.added" or (kind == "turn.created" and isinstance(event.get("turn"), dict)
                                            and event["turn"].get("role") == "user"):
        return {"type": "caller_activity"}
    if kind == "turn.done":
        turn = event.get("turn") if isinstance(event.get("turn"), dict) else {}
        if turn.get("role") in {"user", "assistant"} and isinstance(turn.get("transcript"), str) and turn["transcript"].strip():
            return {"type": "transcript", "role": turn["role"], "text": turn["transcript"].strip(),
                    "id": str(turn.get("id") or "")}
        return None
    if kind == "delegation.created":
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        if item.get("type") != "delegation" or item.get("target") != "client" or not item.get("id"):
            return None
        text = "".join(c.get("text", "") for c in item.get("content") or () if isinstance(c, dict)
                       and c.get("type") == "input_text" and isinstance(c.get("text"), str))
        # The item's input_text is the caller's own turn (Codex reads it as ``input_transcript``), and it can come
        # before that turn's ``turn.done``: ``spoken`` tells the call service these are the caller's words.
        return {"type": "delegation", "id": str(item["id"]), "text": text, "spoken": True}
    if kind == "error":
        error = event.get("error") if isinstance(event.get("error"), dict) else {}
        return {"type": "error", "message": str(error.get("message") or error.get("type") or "error")[:300]}
    if kind == "session.closed":
        return {"type": "closed"}
    return None


class DirectGptLive:
    """One call. ``http_factory`` makes an aiohttp-style client session; ``credentials`` returns Hermes's openai-codex
    runtime credential (``api_key``, ``base_url``). Both are injectable for tests. ``voice`` is the
    session's voice; empty means the account's."""

    MEDIA = "webrtc"
    NOTIFY_WAKES = False  # ``notify`` gives context only; nothing makes the voice respond to it (module docstring)

    def __init__(self, *, http_factory: Optional[Callable[[], Any]] = None,
                 credentials: Callable[[], dict] = _hermes_codex_credentials, model: str = DEFAULT_MODEL,
                 voice: str = "", extra_session: Optional[dict] = None):
        self._http_factory, self._credentials, self.model = http_factory, credentials, model or DEFAULT_MODEL
        self.voice, self.extra_session = voice, dict(extra_session or {})
        self.opening_cue = ""  # the fresh call's prepared opening, until ``greet`` says it
        self._http: Any = None
        self._ws: Any = None
        self._headers: dict[str, str] = {}
        self.call_id = ""

    async def _client(self) -> Any:
        if self._http is None:
            if self._http_factory is None:
                import aiohttp
                self._http_factory = aiohttp.ClientSession
            self._http = self._http_factory()
        return self._http

    async def open(self, instructions: str, memory: str = "", opening: str = "", offer_sdp: str = "",
                   welcome: bool = False, resume: Optional[str] = None) -> str:
        """Create the call for the consumer's WebRTC ``offer_sdp`` and connect its sideband; the SDP answer. V3 has no
        welcome control. A fresh call's prepared opening is kept for ``greet`` (said once the call is up), not put in
        the startup message; without one, ``welcome`` (no brief) still asks the voice to greet first there
        (``GREET_FIRST``). A resumed session gets neither."""
        line = opening.strip() if resume is None and opening else ""
        self.opening_cue = OPENING_CUE.format(line=json.dumps(line, ensure_ascii=False)) if line else ""
        startup = startup_text(memory, "" if line else opening, missing=welcome, resume=resume)
        if resume is None and welcome and not line:  # no prepared line: the voice opens on its own
            greet = GREET_FIRST.format(how="")
            startup = f"{startup}\n\n{greet}" if startup else greet

        async def steps() -> str:
            answer = await self._create_call(offer_sdp, instructions, startup)
            await self._connect_sideband()
            return answer
        try:  # bounded: a hung step (live: a sideband connect that never returned) fails the open, which closes us
            return await asyncio.wait_for(steps(), OPEN_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise DirectLiveError(f"the call did not open within {OPEN_TIMEOUT_S:.0f} s") from None

    async def _create_call(self, offer_sdp: str, instructions: str, startup: str) -> str:
        from agent.codex_headers import codex_cloudflare_headers
        creds = await asyncio.to_thread(self._credentials)
        token, base = str(creds.get("api_key") or ""), str(creds.get("base_url") or "").rstrip("/")
        if not token or not base:
            raise DirectLiveError("no openai-codex login in Hermes")
        self._headers = {**codex_cloudflare_headers(token, base_url=base), "Authorization": f"Bearer {token}",
                         "openai-alpha": "quicksilver=v2", "x-session-id": str(uuid.uuid4())}
        http = await self._client()
        body = {"sdp": offer_sdp, "session": session_json(instructions, startup, self.model, self.voice, self.extra_session)}
        async with http.post(f"{base}/realtime/calls?intent=quicksilver&architecture=avas", json=body,
                             headers=self._headers) as resp:
            text = await resp.text()
            if resp.status >= 300:
                detail = ""
                try:
                    detail = str((json.loads(text).get("error") or {}).get("type") or "")
                except Exception:
                    pass
                raise DirectLiveError(f"call refused (HTTP {resp.status}{': ' + detail if detail else ''})")
            self.call_id = _call_id(str(resp.headers.get("Location") or ""))
        if not self.call_id or not text.strip():
            raise DirectLiveError("call answer without SDP or call id")
        return text

    async def _connect_sideband(self) -> None:
        http = await self._client()
        self._ws = await http.ws_connect(SIDEBAND_URL.format(call_id=self.call_id), headers=self._headers)

    async def events(self) -> AsyncIterator[dict]:
        async for message in self._ws:
            data = getattr(message, "data", message)
            if not isinstance(data, str):
                continue
            try:
                event = normalize(json.loads(data))
            except ValueError:
                continue
            if event is not None:
                yield event

    async def _send(self, event: dict) -> None:
        await self._ws.send_str(json.dumps(event, ensure_ascii=False))

    async def commentary(self, delegation_id: str, text: str) -> None:
        for chunk in _chunks(text):
            await self._send({"type": "delegation.context.append", "delegation_item_id": delegation_id,
                              "channel": "speakable", "content": _content(chunk)})

    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None:
        for chunk in _chunks(text):
            if delegation_id is not None:
                await self._send({"type": "delegation.context.append", "delegation_item_id": delegation_id,
                                  "channel": "commentary", "content": _content(chunk)})
            else:
                await self._send({"type": "session.context.append", "channel": "commentary", "content": _content(chunk)})

    async def notify(self, text: str) -> None:
        """A text that arrived: on ``speakable``, as Codex's ``appendSpeech``, so the voice may bring it up (respond to
        the text, never recite it). Nothing makes it respond now: V3 has no response request with client delegation."""
        for chunk in _chunks(text):
            await self._send({"type": "session.context.append", "channel": "speakable", "content": _content(chunk)})

    async def greet(self) -> bool:
        """Say the fresh call's prepared opening now, once (``OPENING_CUE`` on ``speakable``). False when there is none
        (or it was said or dropped already)."""
        cue, self.opening_cue = self.opening_cue, ""
        if not cue:
            return False
        for chunk in _chunks(cue):
            await self._send({"type": "session.context.append", "channel": "speakable", "content": _content(chunk)})
        return True

    async def send_audio(self, pcm: bytes) -> None:
        raise Unsupported("GPT-Live direct carries audio on the consumer's WebRTC peer")

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._send({"type": "session.close"})
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._http is not None:
            try:
                await self._http.close()
            except Exception:
                pass
            self._http = None
        self._headers = {}
