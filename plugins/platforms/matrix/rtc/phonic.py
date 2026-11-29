"""Phonic (``voice_backend`` ``phonic``): a speech-to-speech voice agent over Phonic's STS WebSocket, held by the gateway.

Phonic carries audio and control on one socket, so this is a pcm backend: the consumer relays the call's 24 kHz PCM
through the gateway and the API key (``PHONIC_API_KEY``, resolved by Hermes's secret scope) never leaves it.
Measured behaviour: ``PHONIC-RESEARCH.md`` §10.

  open          ``config`` (model, voice, system prompt, tools), then ``ready_to_start_conversation``. Phonic has no
                startup-items field and lets the prompt change once per call, so the session instructions and Kip's
                brief (``voice_backend.startup_text``) are the initial system prompt.
  delegation    the inline ``custom_websocket`` tool ``ask_kip``: async with ``wait_for_response`` (the voice keeps the
                caller company and speaks the result when it lands), timeout at Phonic's 180 s ceiling, because a
                result after the timeout is rejected.
  commentary    ``tool_call_output`` (read and paraphrased by the voice).
  thinking      ``add_system_message`` (silent, does not interrupt). It does not reach a pending tool call's reply,
                so delegation progress is Unsupported.
  notify        ``add_system_message``, then a bare ``generate_reply`` once neither side is speaking: the voice
                brings it up in its own words (a text that arrived). Phonic applies a system message only to replies
                that start after it, so without the wake the voice would hold it until the caller next spoke.
  transcripts   caller: the word-by-word ``input_text`` between ``user_started_speaking`` and
                ``user_finished_speaking``; voice: ``audio_chunk.text`` from ``assistant_started_speaking`` to
                ``assistant_finished_speaking``, or ``interrupted_response.text`` (what was actually spoken).
  opener        Phonic stays silent until something lets it speak. ``opener="poke"`` sets Phonic's own no-input
                poke with model-written text (the agent knows the caller went quiet, and waits while it speaks);
                ``"welcome"`` lets it generate a welcome at the start; ``"none"`` waits for the caller.
  2 h cap       Phonic ends a conversation at ``max_conversation_duration_sec`` (7200, close code 4505): the call
                ends with the structured reason ``voice_duration_cap``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from .voice_backend import Unsupported, startup_text

logger = logging.getLogger(__name__)

STS_URL = "wss://api.phonic.ai/v1/sts/ws"
FRAME_BYTES = 960  # 20 ms of 24 kHz mono PCM16, Phonic's batch size
FRAME_S = 0.02
MAX_BUFFER = FRAME_BYTES * 200  # 4 s of caller audio waiting to go up (said while the session opened)
CATCH_UP = 3  # frames a tick while behind real time
KIP_TOOL = "ask_kip"
TOOL_TIMEOUT_MS = 180_000  # Phonic's ceiling
MAX_CALL_S = 7200
CLOSE_DURATION_CAP = 4505
MIDCALL_POKE_S = 45  # Phonic allows 1-120 s, one value for the whole call
SILENCE = bytes(FRAME_BYTES)


class PhonicError(RuntimeError):
    """The conversation could not be started or kept (never carries the key)."""


def _api_key() -> str:
    from agent.secret_scope import get_secret_str
    return get_secret_str("PHONIC_API_KEY")


def kip_tool() -> dict:
    return {
        "type": "custom_websocket",
        "tool_schema": {"type": "function", "function": {
            "name": KIP_TOOL, "strict": True,
            "description": "Your own deeper memory and tools: hang up this call, search the web, send texts, read "
                           "texts and mark them read, look at this machine, recall memory and past work. Use it for "
                           "anything beyond small talk; what you find comes back as this tool's result.",
            "parameters": {"type": "object", "additionalProperties": False, "required": ["request"],
                           "properties": {"request": {"type": "string",
                                                      "description": "What to do or find out, in the caller's words."}}}}},
        "execution_mode": "async",
        "wait_for_response": True,
        "allow_tool_chaining": False,  # required with wait_for_response
        "tool_call_output_timeout_ms": TOOL_TIMEOUT_MS,
    }


# Interruption and turn-taking as the ``kip`` agent on Alex's Phonic account has them (read-only): a slower
# interruption response (three words to cut in) and light backchannel. Its welcome is not interruptible; ours is,
# because a caller who speaks first must never be talked over.
KIP_AGENT_TURN_TAKING = {"turn_taking": "standard", "min_words_to_interrupt": 3, "enable_assistant_backchannel": True,
                         "assistant_backchannel_aggressiveness": 0.1}


# Phonic's own way to stay quiet: the model calls it instead of speaking (``assistant_chose_not_to_respond``);
# ``respond_after_sec`` None means it then stays silent until the caller speaks.
STAY_QUIET_TOOL = {"type": "built_in", "name": "choose_not_to_respond", "tool_config": {"respond_after_sec": None}}


def config_message(*, model: str, voice: str, speed: float, instructions: str, startup: str, opening: str,
                   poke_s: Optional[int] = None) -> dict:
    """The conversation's ``config``: everything Phonic needs at the start (no prose of ours beyond the instructions)."""
    message: dict[str, Any] = {
        "type": "config", "model": model, "voice_id": voice, "audio_speed": speed,
        "system_prompt": f"{instructions}\n\n{startup}" if startup else instructions,
        "input_format": "pcm_24000", "output_format": "pcm_24000",
        "generate_welcome_message": opening == "welcome",
        # Mid-call silence: Phonic's poke always speaks (measured: it never ended in choose_not_to_respond), so it is
        # long; the model writes it from the conversation so far.
        "no_input_poke_sec": poke_s or MIDCALL_POKE_S, "generate_no_input_poke_text": True,
        "max_conversation_duration_sec": MAX_CALL_S,
        "tools": [kip_tool(), STAY_QUIET_TOOL],
        **KIP_AGENT_TURN_TAKING,
    }
    return message


async def _aiohttp_connect(url: str, headers: dict) -> Any:
    import aiohttp
    session = aiohttp.ClientSession()
    try:
        ws = await session.ws_connect(url, headers=headers, max_msg_size=0, heartbeat=20)
    except Exception:
        await session.close()
        raise
    ws._hermes_session = session  # closed with the socket
    return ws


class PhonicVoice:
    """One Phonic conversation. ``connect(url, headers)`` returns an aiohttp-style WebSocket; ``api_key`` resolves the
    key. Both are injectable for tests."""

    MEDIA = "pcm"

    def __init__(self, *, model: str = "phonic-1.1", voice: str = "stella", speed: float = 1.2, opener: str = "welcome",
                 poke_s: Optional[int] = None,
                 connect: Callable[[str, dict], Awaitable[Any]] = _aiohttp_connect,
                 api_key: Callable[[], str] = _api_key):
        self.model, self.voice, self.speed, self.opener, self.poke_s = model, voice, float(speed), opener, poke_s
        self._connect, self._api_key = connect, api_key
        self._ws: Any = None
        self._events: asyncio.Queue = asyncio.Queue()
        self._up = bytearray()
        self._tasks: list[asyncio.Task] = []
        self._heard: list[str] = []
        self._heard_done = False
        self._user_speaking = self._voice_speaking = False
        self._reply_due = 0.0  # when the caller stopped (or a result went back) and the voice's answer is still to come
        self._voice_heard = 0.0  # when the voice's last non-silent audio went by (Phonic does not mark every utterance)
        self._wake_pending = False
        self._said: list[str] = []
        self._n = 0
        self.conversation_id = ""

    async def open(self, instructions: str, memory: str = "", opening: str = "", offer_sdp: str = "") -> str:
        key = self._api_key()
        if not key:
            raise PhonicError("no PHONIC_API_KEY in Hermes's environment")
        try:
            self._ws = await self._connect(STS_URL, {"Authorization": f"Bearer {key}"})
        except Exception as exc:
            raise PhonicError(f"STS socket not opened ({type(exc).__name__})") from None
        await self._send(config_message(model=self.model, voice=self.voice, speed=self.speed, poke_s=self.poke_s,
                                        instructions=instructions,
                                        startup=startup_text(memory, opening),
                                        opening=self.opener if opening else "none"))
        while True:  # the first answer is readiness or a refusal
            message = await asyncio.wait_for(self._receive(), 15)
            if message is None:
                raise PhonicError(f"STS socket closed before the conversation started ({self._close_code()})")
            if message.get("type") == "ready_to_start_conversation":
                break
            if message.get("type") == "error":
                raise PhonicError(f"conversation refused: {_error_text(message)}")
        self._tasks = [asyncio.ensure_future(self._read()), asyncio.ensure_future(self._pace())]
        return ""

    async def _receive(self) -> Optional[dict]:
        async for message in self._ws:
            data = getattr(message, "data", message)
            if isinstance(data, str):
                with contextlib.suppress(ValueError):
                    return json.loads(data)
        return None

    def _close_code(self) -> Any:
        return getattr(self._ws, "close_code", None)

    async def _send(self, message: dict) -> None:
        await self._ws.send_str(json.dumps(message, ensure_ascii=False))

    def _emit(self, event: dict) -> None:
        self._events.put_nowait(event)

    def _transcript(self, role: str, parts: list[str]) -> None:
        text = (" " if role == "user" else "").join(p.strip() if role == "user" else p for p in parts).strip()
        parts.clear()
        if text:
            self._n += 1
            self._emit({"type": "transcript", "role": role, "text": text,
                        "id": f"phonic-{self.conversation_id or 'conv'}-{self._n}"})

    async def _read(self) -> None:
        reason = ""
        try:
            while True:
                message = await self._receive()
                if message is None:
                    break
                reason = self._on_message(message) or reason
                if reason:
                    break
        except Exception as exc:
            self._emit({"type": "error", "message": f"STS socket lost ({type(exc).__name__})"})
        if not reason and self._close_code() == CLOSE_DURATION_CAP:
            reason = "voice_duration_cap"
        self._transcript("user", self._heard)
        self._transcript("assistant", self._said)
        self._emit({"type": "closed", **({"reason": reason} if reason else {})})

    def _on_message(self, message: dict) -> str:  # noqa: C901 - one dispatch over Phonic's event types
        kind = message.get("type")
        if self._heard_done and kind not in {"input_text", "audio_chunk"}:  # last words can trail the finish
            self._heard_done = False
            self._transcript("user", self._heard)
        if kind in _SPEAKING:
            who, on = _SPEAKING[kind]
            setattr(self, who, on)
            if kind == "user_finished_speaking":
                self._reply_due = time.monotonic()
            elif kind in _REPLY_DONE:
                self._reply_due = 0.0
            self._wake_if_quiet()
        elif kind in _REPLY_DONE:
            self._reply_due = 0.0
            self._wake_if_quiet()
        if kind == "audio_chunk":
            if message.get("text"):
                self._said.append(message["text"])
            if message.get("audio"):
                pcm = base64.b64decode(message["audio"])
                if pcm.strip(b"\0"):  # idle frames are digital silence; anything else is the voice talking
                    self._voice_heard = time.monotonic()
                self._emit({"type": "audio", "pcm": pcm})
        elif kind == "input_text" and message.get("text"):
            self._heard.append(message["text"])
        elif kind == "user_finished_speaking":
            self._heard_done = True
        elif kind == "assistant_finished_speaking":
            self._transcript("assistant", self._said)
        elif kind == "interrupted_response":
            self._said[:] = [str(message.get("text") or "")]  # what was actually spoken
            self._transcript("assistant", self._said)
        elif kind == "tool_call" and message.get("tool_name") == KIP_TOOL:
            params = message.get("parameters") if isinstance(message.get("parameters"), dict) else {}
            self._emit({"type": "delegation", "id": str(message.get("tool_call_id") or ""),
                        "text": str(params.get("request") or "")})
        elif kind == "tool_call_output_processed" and message.get("timed_out"):
            self._emit({"type": "error", "message": "delegation timed out at Phonic's tool timeout"})
        elif kind == "conversation_created":
            self.conversation_id = str(message.get("conversation_id") or "")
        elif kind == "error":
            self._emit({"type": "error", "message": _error_text(message)})
        elif kind == "assistant_ended_conversation":
            return "voice_ended_conversation"
        return ""

    async def _pace(self) -> None:
        """Caller audio up in 20 ms frames at real time, silence when there is none (Phonic closes an idle socket).
        Behind real time (the caller spoke while the session opened) it sends up to ``CATCH_UP`` frames a tick, so a
        backlog drains instead of delaying every later word."""
        loop = asyncio.get_running_loop()
        tick = loop.time()
        while self._ws is not None and not self._ws.closed:
            for _ in range(max(1, min(CATCH_UP, len(self._up) // FRAME_BYTES))):
                frame, self._up[:FRAME_BYTES] = bytes(self._up[:FRAME_BYTES]), b""
                try:
                    await self._send({"type": "audio_chunk",
                                      "audio": base64.b64encode(frame.ljust(FRAME_BYTES, b"\0") if frame else SILENCE).decode()})
                except Exception:
                    return  # the socket is closing; the reader reports it
            tick += FRAME_S
            self._wake_if_quiet()  # a reply grace that ran out
            await asyncio.sleep(max(0.0, tick - loop.time()))

    async def events(self) -> AsyncIterator[dict]:
        while True:
            event = await self._events.get()
            yield event
            if event["type"] == "closed":
                return

    async def commentary(self, delegation_id: str, text: str) -> None:
        await self._send({"type": "tool_call_output", "tool_call_id": delegation_id, "output": text})
        self._reply_due = time.monotonic()  # the voice is about to speak the result

    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None:
        if delegation_id is not None:
            raise Unsupported("add_system_message does not reach a pending tool call's reply")
        await self._send({"type": "add_system_message", "system_message": text})

    async def notify(self, text: str) -> None:
        """Something the caller should hear about (a text that arrived): silent context now (``add_system_message``),
        then a bare ``generate_reply`` at the next gap so the voice brings it up in its own words. Never mid-utterance."""
        await self._send({"type": "add_system_message", "system_message": text})
        self._wake_pending = True
        self._wake_if_quiet()

    def _wake_if_quiet(self) -> None:
        """At a real gap: neither side speaking, and no answer to the caller about to start (the voice replies, or
        ``REPLY_GRACE_S`` passes without one)."""
        now = time.monotonic()
        answering = self._reply_due and now - self._reply_due < REPLY_GRACE_S
        talking = self._voice_speaking or now - self._voice_heard < VOICE_TAIL_S
        if self._wake_pending and not (self._user_speaking or talking or answering) and self._ws is not None:
            self._wake_pending = False
            asyncio.ensure_future(self._send({"type": "generate_reply"}))

    async def send_audio(self, pcm: bytes) -> None:
        self._up += pcm
        if len(self._up) > MAX_BUFFER:  # behind real time: keep the latest second
            del self._up[:len(self._up) - MAX_BUFFER]

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        for task in self._tasks:
            task.cancel()
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
            session = getattr(ws, "_hermes_session", None)
            if session is not None:
                with contextlib.suppress(Exception):
                    await session.close()


# The voice's answer to the caller is over (or it chose not to give one).
_REPLY_DONE = {"assistant_finished_speaking", "interrupted_response", "assistant_chose_not_to_respond"}
REPLY_GRACE_S = 3.0
VOICE_TAIL_S = 1.0  # non-silent audio this recent: the voice is still talking (Phonic does not mark every utterance)

# Phonic's speaking events -> (flag, value): a wake waits for both sides to be quiet.
_SPEAKING = {"user_started_speaking": ("_user_speaking", True), "user_finished_speaking": ("_user_speaking", False),
             "assistant_started_speaking": ("_voice_speaking", True),
             "assistant_finished_speaking": ("_voice_speaking", False),
             "interrupted_response": ("_voice_speaking", False)}


def _error_text(message: dict) -> str:
    error = message.get("error")
    if isinstance(error, dict):
        detail = {k: v for k, v in error.items() if k != "message"}
        text = f"{error.get('message') or 'error'}{' ' + json.dumps(detail)[:200] if detail else ''}"
    else:
        text = error or message.get("message")
    return str(text or "error")[:400]
