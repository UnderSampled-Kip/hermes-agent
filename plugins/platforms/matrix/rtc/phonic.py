"""Phonic (``voice_backend`` ``phonic``): a speech-to-speech voice agent over Phonic's STS WebSocket, held by the gateway.

Phonic carries audio and control on one socket, so this is a pcm backend: the consumer relays the call's 24 kHz PCM
through the gateway and the API key (``PHONIC_API_KEY``, resolved by Hermes's secret scope) never leaves it.
Measured behaviour: ``PHONIC-RESEARCH.md`` §10.

  open          ``config`` (model, voice, system prompt, tools), then ``ready_to_start_conversation``. Phonic has no
                startup-items field and lets the prompt change once per call, so the session instructions and Kip's
                brief (``voice_backend.startup_text``) are the initial system prompt.
  delegation    the inline ``custom_websocket`` tool ``dig_in``: async with ``wait_for_response`` (the voice keeps the
                caller company and speaks the result when it lands), timeout at Phonic's 180 s ceiling, because a
                result after the timeout is rejected.
  commentary    ``tool_call_output`` (read and paraphrased by the voice). Phonic voices it on its own (measured
                0.24-0.66 s after it lands); when the voice has not started within ``RESULT_GRACE_S`` and the caller
                is not saying words, a bare ``generate_reply`` asks for the reply. On the 2026-11-25 call three
                results sat unspoken until the caller spoke: Phonic had left the voice's pre-tool line open (0 ms
                or held until the caller's next words) and delivered nothing while it waited.
  hang up       the inline ``custom_websocket`` tool ``hang_up`` (async, no response awaited): the voice calls it once the
                caller is clearly done. The call ends when Phonic says the voice has finished and no non-silent audio
                has come for ``HANGUP_TAIL_S`` (Phonic paces speech at real time, and streams silence frames while
                idle, so those never count), at most ``HANGUP_MAX_S`` after the request. A voice that called it without
                a goodbye since the caller last spoke, and has still not started ``GOODBYE_CHECK_S`` later, is asked for
                one (``generate_reply`` with a system message).
                One goodbye: once the voice has finished a goodbye after the request, the call ends ``HANGUP_TAIL_S``
                later even if it starts talking again, and a goodbye still going ``GOODBYE_MAX_S`` after the request is
                cut there (2026-11-26 16:15 and 16:28: one 9-10 s stretch of three goodbyes, "I'm still here if you
                need anything else", from an async tool Phonic "fires and forgets" while the conversation goes on; the
                tool's Phonic flags forbid that, and this holds if they don't).
                Only substantive new speech from the caller cancels (``_cancels_hangup``): a farewell or filler
                ("Uh, goodbye", "Bye.", "Hello?") does not. The gateway then ends the call as ``matrix_call hangup``
                does, so Kip gets the usual ``call:ended`` turn.
  thinking      ``add_system_message`` (silent, does not interrupt). It does not reach a pending tool call's reply,
                so delegation progress is Unsupported.
  notify        ``add_system_message``, then a bare ``generate_reply`` once neither side is speaking: the voice
                brings it up in its own words (a text that arrived). Phonic applies a system message only to replies
                that start after it, so without the wake the voice would hold it until the caller next spoke.
  transcripts   caller: the word-by-word ``input_text`` between ``user_started_speaking`` and
                ``user_finished_speaking``; voice: ``audio_chunk.text`` from ``assistant_started_speaking`` to
                ``assistant_finished_speaking``, or ``interrupted_response.text`` (what was actually spoken).
  opener        with a suggested opening, or on a resumed call (from the call so far, never the opening again), Phonic
                writes its own welcome (``generate_welcome_message``); mid-call
                silence gets one model-written poke after ``MIDCALL_POKE_S`` (a poke always speaks; measured).
  settings      the unified ``model`` / ``voice`` / ``speed`` become ``model`` / ``voice_id`` / ``audio_speed``;
                ``rtc_voice_providers.phonic.extra_session`` passes straight into ``config`` (``voice_backend``: which
                fields are ours, the defaults, and the refusal of a passthrough key that names one of ours).
  2 h cap       Phonic ends a conversation at its ``max_conversation_duration_sec`` (default 7200, close code 4505):
                the call ends with the structured reason ``voice_duration_cap``.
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
VOICES_URL = "https://api.phonic.ai/v1/voices"
FRAME_BYTES = 960  # 20 ms of 24 kHz mono PCM16, Phonic's batch size
FRAME_S = 0.02
MAX_BUFFER = FRAME_BYTES * 200  # 4 s of caller audio waiting to go up (said while the session opened)
CATCH_UP = 3  # frames a tick while behind real time
RESULT_GRACE_S = 1.5  # a delegation result Phonic has not started voicing by now is asked for (it normally takes <0.7 s)
WORDS_RECENT_S = 0.8  # the caller said a word this recently: they are talking, and Phonic answers after them
VOICE_TOOL = "dig_in"  # the voice's delegation: its own deeper mind, memory, tools and helpers
QUICK_TOOL = "remember"  # the same delegation for fast recall in a sentence or two (Kip is told to be brief)
TOOL_TIMEOUT_MS = 180_000  # Phonic's ceiling
HANGUP_TOOL = "hang_up"  # the voice ends the call itself once the caller is done (after its goodbye has played out)
HANGUP_SETTLE_S = 1.0  # a goodbye said just after the tool call has started by now
# Past the voice's last non-silent audio: the consumer's and the network's latency, so the last syllable is heard. A
# play-out clock of every forwarded frame overshot: Phonic's idle silence frames arrive about as fast as real time, so
# any backlog never drained (2026-11-26 15:02:26: the goodbye had ended, the call stayed up 2.6 s until the caller's
# own "Bye." cancelled it).
HANGUP_TAIL_S = 0.8
HANGUP_MAX_S = 20.0  # the voice never ends its turn: hang up anyway
GOODBYE_MAX_S = 6.0  # a goodbye still going this long after the request is chatter: the call ends anyway
GOODBYE_CHECK_S = 0.8  # a voice that called hang_up silent and has not started speaking by then is asked for a goodbye
GOODBYE_WAIT_S = 4.0  # a voice asked for its missing goodbye that has not started by then: hang up anyway
GOODBYE_PROMPT = ("You are hanging up this call now. Say a short goodbye to the caller in your own words, and nothing "
                  "else.")
# A caller utterance after a hang-up request cancels it only when it is substantive: a hold phrase, or at least
# HOLD_WORDS words that are neither farewell nor filler. "Uh, goodbye" (15:02:03) and "Bye." (15:02:29) did cancel it.
HOLD_PHRASES = ("wait", "hold on", "hang on", "one more", "actually", "don't", "do not", "not yet", "stop")
HOLD_WORDS = 4
FAREWELL_WORDS = frozenset(
    "bye goodbye byebye see ya you later soon talk take care thanks thank cheers ok okay yep yes yeah yup sure alright "
    "right great good night goodnight uh um mm mhm hmm oh ah hello hi too then so cool perfect love kip same have nice "
    "day evening morning".split())
CLOSE_DURATION_CAP = 4505
MIDCALL_POKE_S = 45  # Phonic allows 1-120 s, one value for the whole call
SILENCE = bytes(FRAME_BYTES)


class PhonicError(RuntimeError):
    """The conversation could not be started or kept (never carries the key)."""


def _api_key() -> str:
    from agent.secret_scope import get_secret_str
    return get_secret_str("PHONIC_API_KEY")


def voice_catalog() -> tuple[str, str, Callable[[], list[str]]]:
    """Phonic's voice list (``GET /v1/voices``): (its URL, the key it is read with, a fetch returning the voice ids,
    or [] when it cannot be read). Phonic has no models endpoint (``/v1/models`` is 404), so models are listed in
    ``voice_backend.PROVIDERS``."""
    import urllib.request
    key = _api_key()

    def fetch() -> list[str]:
        request = urllib.request.Request(VOICES_URL, headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                voices = json.load(response).get("voices") or []
        except Exception as exc:
            logger.info("Phonic voices not read (%s)", type(exc).__name__)
            return []
        return [str(v["id"]) for v in voices if isinstance(v, dict) and v.get("id")]
    return (VOICES_URL, key, fetch) if key else ("", "", lambda: [])


def dig_in_tool() -> dict:
    return {
        "type": "custom_websocket",
        "tool_schema": {"type": "function", "function": {
            "name": VOICE_TOOL, "strict": True,
            "description": "Reach your own deeper mind: your memory, files, tools and helpers. Use it to do things "
                           "(search the web, send and read texts, look at this machine, recall "
                           "memory and past work), to find out anything you don't know rather than guess, and to "
                           "think something through. The result is what you did, found or worked out: tell it as "
                           "your own, in the first person ('I sent you…', 'I worked out…').",
            "parameters": {"type": "object", "additionalProperties": False, "required": ["request"],
                           "properties": {"request": {"type": "string",
                                                      "description": "What to do, find out or think through."}}}}},
        "execution_mode": "async",
        "wait_for_response": True,
        "allow_tool_chaining": False,  # required with wait_for_response
        "tool_call_output_timeout_ms": TOOL_TIMEOUT_MS,
    }


def remember_tool() -> dict:
    """``dig_in``'s quick sibling: the same delegation, for recall in a sentence or two (Kip's turn gets a notice to
    answer briefly, without long tool runs). It is the voice's way not to guess, so it is described to be used often."""
    tool = dig_in_tool()
    tool["tool_schema"]["function"].update({
        "name": QUICK_TOOL,
        "description": "Recall what you know, fast: what we were doing, what's pending, whether something actually "
                       "happened or got done, a name, a number, a detail. The answer comes back in a sentence or two "
                       "within seconds. Use it whenever you would otherwise guess, and whenever you're missing "
                       "context. For anything that takes doing (searching, sending, reading files, working something "
                       "out), use dig_in instead.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["question"],
                       "properties": {"question": {"type": "string",
                                                   "description": "What to recall or check, as a short question."}}}})
    return tool


def hang_up_tool() -> dict:
    """The voice's own hang-up. Async and not awaited: the voice says goodbye while the gateway waits for it to finish
    and for that audio to play out, then ends the call (``PhonicVoice._hangup_if_done``)."""
    return {
        "type": "custom_websocket",
        "tool_schema": {"type": "function", "function": {
            "name": HANGUP_TOOL, "strict": True,
            "description": "End this call. Only when the caller is clearly done: they said goodbye or bye, or told you "
                           "to hang up. Never on your own initiative, never mid-conversation, never while they are "
                           "still talking or waiting on something you said you'd do. Say your short goodbye out loud "
                           "first, then call this; the line stays open until your goodbye has been heard.",
            "parameters": {"type": "object", "additionalProperties": False, "required": [], "properties": {}}}},
        "execution_mode": "async",
        "wait_for_response": False,
        # Phonic's own timing flags (docs/build/tools/how_tools_execute.md): the goodbye is spoken first and the tool
        # is dispatched once it has been said, and no reply follows the tool. Without the last, Phonic generated a
        # second goodbye after the call (2026-11-26 16:15:27: two back to back, 11 s to hang up).
        "require_speech_before_tool_call": True,
        "wait_for_speech_before_tool_call": True,
        "forbid_speech_after_tool_call": True,
        "tool_call_output_timeout_ms": 30_000,
    }


# Phonic's own way to stay quiet: the model calls it instead of speaking (``assistant_chose_not_to_respond``);
# ``respond_after_sec`` None means it then stays silent until the caller speaks.
STAY_QUIET_TOOL = {"type": "built_in", "name": "choose_not_to_respond", "tool_config": {"respond_after_sec": None}}


def config_message(*, model: str, voice: str, instructions: str, startup: str, opening: str,
                   speed: Optional[float] = None, poke_s: Optional[int] = None,
                   extra_session: Optional[dict] = None) -> dict:
    """The conversation's ``config``: the fields this design owns (``voice_backend.PROVIDERS["phonic"]["owned"]``),
    then the passthrough ``extra_session`` as given (already checked: none of it is ours). Nothing else is set, so
    Phonic applies its own defaults (e.g. its 2 h ``max_conversation_duration_sec``)."""
    message: dict[str, Any] = {
        "type": "config", "model": model, **({"voice_id": voice} if voice else {}),  # no voice: Phonic's default
        "system_prompt": f"{instructions}\n\n{startup}" if startup else instructions,
        "input_format": "pcm_24000", "output_format": "pcm_24000",
        "generate_welcome_message": opening == "welcome",
        # Mid-call silence: Phonic's poke always speaks (measured: it never ended in choose_not_to_respond), so it is
        # long; the model writes it from the conversation so far.
        "no_input_poke_sec": poke_s or MIDCALL_POKE_S, "generate_no_input_poke_text": True,
        "tools": [dig_in_tool(), remember_tool(), hang_up_tool(), STAY_QUIET_TOOL],
    }
    if speed is not None:
        message["audio_speed"] = speed
    message.update(extra_session or {})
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
    NOTIFY_WAKES = True  # ``notify`` ends in a reply request (``generate_reply``) at the next gap

    def __init__(self, *, model: str = "phonic-1.1", voice: str = "", speed: Optional[float] = None,
                 extra_session: Optional[dict] = None, opener: str = "welcome", poke_s: Optional[int] = None,
                 connect: Callable[[str, dict], Awaitable[Any]] = _aiohttp_connect,
                 api_key: Callable[[], str] = _api_key):
        self.model, self.voice, self.speed, self.opener, self.poke_s = model, voice, speed, opener, poke_s
        self.extra_session = dict(extra_session or {})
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
        self._result_due = 0.0  # when a delegation result went back and the voice has not started voicing it
        self._words_heard = 0.0  # when the caller's last transcribed word arrived
        self._said: list[str] = []
        self._hangup_at = 0.0  # when the voice asked to hang up (0: it has not)
        self._goodbye_check = False  # the voice called hang_up without having spoken since the caller: see if it does
        self._goodbye_asked = 0.0  # when the voice, hanging up without a goodbye, was asked for one
        self._user_started = 0.0  # when the caller's current (or last) utterance started
        self._voice_started = 0.0  # when the voice last took the floor
        self._voice_since_caller = False  # the voice has spoken since the caller last finished
        self._voice_finished = 0.0  # when the voice last finished (or was cut off)
        self._goodbye_end = 0.0  # when the voice finished its goodbye, hanging up (0: not yet)
        self._hangup_ids: set[str] = set()
        self._n = 0
        self.conversation_id = ""

    async def open(self, instructions: str, memory: str = "", opening: str = "", offer_sdp: str = "",
                   welcome: bool = False, resume: Optional[str] = None) -> str:
        key = self._api_key()
        if not key:
            raise PhonicError("no PHONIC_API_KEY in Hermes's environment")
        try:
            self._ws = await self._connect(STS_URL, {"Authorization": f"Bearer {key}"})
        except Exception as exc:
            raise PhonicError(f"STS socket not opened ({type(exc).__name__})") from None
        await self._send(config_message(model=self.model, voice=self.voice, speed=self.speed, poke_s=self.poke_s,
                                        extra_session=self.extra_session,
                                        instructions=instructions,
                                        startup=startup_text(memory, opening, missing=welcome, resume=resume),
                                        # resumed: it greets the caller back, written from the call so far
                                        opening=self.opener if opening or welcome or resume is not None else "none"))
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
        if (text and role == "user" and self._hangup_at and self._user_started > self._hangup_at
                and _cancels_hangup(text)):
            self._hangup_at = self._goodbye_asked = self._goodbye_end = 0.0  # the caller is not done after all
            self._goodbye_check = False
            logger.info("Matrix RTC: Phonic hang-up cancelled: the caller said more than a goodbye")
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
        if kind in _LOGGED:
            logger.info("Matrix RTC: Phonic %s%s", kind, _detail(message))
        if kind in {"assistant_finished_speaking", "interrupted_response"}:
            self._voice_finished = time.monotonic()
            if self._hangup_at and not self._goodbye_end and self._voice_started >= self._hangup_at - HANGUP_SETTLE_S:
                self._goodbye_end = self._voice_finished  # its goodbye is said: whatever it starts next is chatter
        if kind == "assistant_started_speaking":
            self._result_due = 0.0  # the voice took the floor: a pending result is being (or will be) voiced
            self._voice_started, self._voice_since_caller = time.monotonic(), True
        elif kind == "user_started_speaking":
            self._user_started = time.monotonic()
        elif kind == "user_finished_speaking":
            self._voice_since_caller = False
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
            self._words_heard = time.monotonic()
        elif kind == "user_finished_speaking":
            self._heard_done = True
        elif kind == "assistant_finished_speaking":
            self._transcript("assistant", self._said)
        elif kind == "interrupted_response":
            self._said[:] = [str(message.get("text") or "")]  # what was actually spoken
            self._transcript("assistant", self._said)
        elif kind == "tool_call" and message.get("tool_name") in (VOICE_TOOL, QUICK_TOOL):
            params = message.get("parameters") if isinstance(message.get("parameters"), dict) else {}
            quick = message.get("tool_name") == QUICK_TOOL
            self._emit({"type": "delegation", "id": str(message.get("tool_call_id") or ""),
                        "text": str(params.get("question" if quick else "request") or ""), "quick": quick})
        elif kind == "tool_call" and message.get("tool_name") == HANGUP_TOOL:
            self._hangup_ids.add(str(message.get("tool_call_id") or ""))
            if not self._hangup_at:
                self._hangup_at = time.monotonic()
                # Speech-first dispatch: the goodbye has already been said (and finished) when the tool arrives.
                self._goodbye_end = (self._voice_finished if self._voice_since_caller and not self._voice_speaking
                                     else 0.0)
                # 15:02:02 the voice went straight to silence; 15:02:18 it spoke 0.1 s after the call. Judged later.
                self._goodbye_check = not self._voice_since_caller and not self._voice_speaking
        elif (kind == "tool_call_output_processed" and message.get("timed_out")
              and str(message.get("tool_call_id") or "") not in self._hangup_ids):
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
            self._ask_for_result()
            self._hangup_if_done()
            await asyncio.sleep(max(0.0, tick - loop.time()))

    async def events(self) -> AsyncIterator[dict]:
        while True:
            event = await self._events.get()
            yield event
            if event["type"] == "closed":
                return

    async def commentary(self, delegation_id: str, text: str) -> None:
        await self._send({"type": "tool_call_output", "tool_call_id": delegation_id, "output": text})
        logger.info("Matrix RTC: Phonic tool_call_output sent (%d chars)", len(text))
        self._reply_due = self._result_due = time.monotonic()  # the voice is about to speak the result

    def _ask_for_result(self) -> None:
        """A result Phonic has not started voicing ``RESULT_GRACE_S`` after it landed, while neither the caller (words)
        nor the voice (audio) is talking: ask for the reply (Phonic's own ``generate_reply``; the result is already in
        its context). Speech is judged from words and audio, not Phonic's speaking flags, which may be what is stuck."""
        now = time.monotonic()
        if (self._result_due and now - self._result_due >= RESULT_GRACE_S and now - self._words_heard >= WORDS_RECENT_S
                and now - self._voice_heard >= VOICE_TAIL_S and self._ws is not None):
            self._result_due = 0.0
            logger.info("Matrix RTC: Phonic had not voiced the delegation result after %.1f s; asking for the reply",
                        RESULT_GRACE_S)
            asyncio.ensure_future(self._send({"type": "generate_reply"}))

    def _hangup_if_done(self) -> None:
        """The voice asked to hang up: once it has stopped (no turn, no recent audio, nothing due) and everything it sent
        has reached the caller (``HANGUP_TAIL_S`` past its last non-silent audio), and any goodbye it was asked for has
        been said, the call ends; at the latest ``HANGUP_MAX_S`` after the request."""
        if not self._hangup_at:
            return
        now = time.monotonic()
        waited = now - self._hangup_at
        if self._goodbye_check and (self._voice_started >= self._hangup_at or self._voice_speaking
                                    or self._voice_heard >= self._hangup_at):
            self._goodbye_check = False  # it is saying goodbye on its own (its turn, or its audio, came)
        elif self._goodbye_check and waited >= GOODBYE_CHECK_S and not self._user_speaking and self._ws is not None:
            self._goodbye_check, self._goodbye_asked = False, now
            logger.info("Matrix RTC: Phonic hang-up without a goodbye; asking the voice for one")
            asyncio.ensure_future(self._send({"type": "generate_reply", "system_message": GOODBYE_PROMPT}))
        quiet = not self._voice_speaking and now - self._voice_heard >= HANGUP_TAIL_S
        goodbye_due = (self._goodbye_asked and self._voice_started < self._goodbye_asked
                       and now - self._goodbye_asked < GOODBYE_WAIT_S)
        # Its goodbye is said and has played out; a turn it started after that is chatter and does not hold the line.
        said = (self._goodbye_end and now - self._goodbye_end >= HANGUP_TAIL_S
                and (self._voice_started > self._goodbye_end or quiet))
        rambling = self._voice_speaking and now - max(self._hangup_at, self._voice_started) >= GOODBYE_MAX_S
        if waited >= HANGUP_MAX_S or rambling or (said and not self._user_speaking) or (
                waited >= HANGUP_SETTLE_S and quiet and not goodbye_due
                and not self._goodbye_check and not self._user_speaking):
            self._hangup_at = self._goodbye_asked = self._goodbye_end = 0.0
            self._goodbye_check = False
            logger.info("Matrix RTC: Phonic voice hung up (%.1f s after asking)", waited)
            self._emit({"type": "hangup"})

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


def _cancels_hangup(text: str) -> bool:
    """A caller utterance after a hang-up request that means they are not done: a hold phrase, or at least
    ``HOLD_WORDS`` words that are neither farewell nor filler. Farewells, thanks and "hello?" never cancel."""
    import re
    lowered = text.lower().replace("\u2019", "'")
    words = re.findall(r"[a-z']+", lowered)
    if any(re.search(rf"\b{re.escape(phrase)}\b", lowered) for phrase in HOLD_PHRASES):
        return True
    return sum(1 for w in words if w.strip("'") not in FAREWELL_WORDS) >= HOLD_WORDS


# Phonic's turn and tool events, logged so a live call's timeline can be read back (no audio, no text bodies).
_LOGGED = {"user_started_speaking", "user_finished_speaking", "assistant_started_speaking", "assistant_finished_speaking",
           "interrupted_response", "assistant_chose_not_to_respond", "tool_call", "tool_call_output_processed",
           "tool_call_interrupted", "conversation_created"}


def _detail(message: dict) -> str:
    if message.get("type") == "tool_call":
        return f" {message.get('tool_name')} {str(message.get('tool_call_id') or '')[-8:]}"
    if message.get("type") == "tool_call_output_processed":
        return f" timed_out={message.get('timed_out')}"
    if message.get("type") == "conversation_created":
        return f" {message.get('conversation_id')}"
    return ""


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
