"""A caller who drops and comes back to the same call gets the call so far, never the opening again.

2026-11-26 19:14 (Phonic, call dceb90c2): Kip answered with the opening "Back again! Is this the leave-and-call-back
test?". The voice said it (19:14:19), Alex said he would leave and asked it to stay on the line, the voice said it
would be right here, and his membership left at 19:14:34.546 (voice stopped). He rejoined the same call at 39.521; the
voice restarted at 40.117 as a fresh Phonic conversation, said the opening again word for word at 41.700, and had none
of the call ("you said the same intro and didn't have your continued context"). Now the next session gets the brief's
memory, ``call: resumed`` and the call so far, no opening, and greets him back in its own words.
"""
import asyncio
import json

import pytest

from plugins.platforms.matrix.rtc import protocol as p
from tests.gateway.test_matrix_rtc import PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _review_service, _ReviewHost
from tests.gateway.test_matrix_rtc_handoff import FakeVoice
from tests.gateway.test_matrix_rtc_phonic import KEY, _WS, _async
from tests.gateway.test_matrix_rtc_voice_gate import _leave, _voice
from tests.waiting import async_wait_until

MEMORY = ("Calling right back after the last test call. It went well. The only test left is him leaving and calling "
          "back, which this call might be.")
OPENING = "Back again! Is this the leave-and-call-back test?"
FIRST_SESSION = [  # what was said before he dropped (state.db, 19:14:19-19:14:32)
    ("assistant", "Back again! Is this the leave-and-call-back test, or are you just happy to hear me?"),
    ("user", "Heh. Yeah, now I'm gonna leave. You stay on the line. Okay?"),
    ("assistant", "Got it, I'll be right here, come back whenever you're ready."),
]


class _Host(_ReviewHost):
    def __init__(self):
        super().__init__()
        self.rows = []

    async def _rtc_record_utterance(self, room_id, call_id, role, text, item_id):
        self.rows.append((role, text))


async def _open_voice(svc, voices):
    """The consumer's offer for the current voice start: the call service opens the voice's session for it."""
    call = svc.calls[ROOM]
    voice = FakeVoice()
    voices.append(voice)
    svc._direct_factory = lambda: voice
    await svc._direct_open(call, call.consumer, "")
    assert call.direct is voice
    return voice


@pytest.mark.asyncio
async def test_live_19_14_40_the_returning_caller_gets_the_call_so_far_not_the_opening_again():
    host, svc, consumers = _review_service(host=_Host())
    voices = []
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # 19:14:10.862: he is in a call
    await svc.on_notification(type("E", (), {"room_id": ROOM, "sender": PEER, "event_id": "$n",
                                             "content": p.notification_content("$m")})())
    await svc.accept(ROOM, requested_by=PEER, memory=MEMORY, opening=OPENING, brief="kip")  # 19:14:16.146
    await async_wait_until(_voice(svc, "on"), timeout=5)  # 19:14:17.186
    first = await _open_voice(svc, voices)
    assert (first.memory, first.opening, first.resume) == (MEMORY, OPENING, None)  # the first session opens the call
    for n, (role, text) in enumerate(FIRST_SESSION):
        first.q.put_nowait({"type": "transcript", "role": role, "text": text, "id": f"i{n}"})
    await async_wait_until(lambda: len(svc.calls[ROOM].said) == 3, timeout=2)

    await svc.on_member_event(_leave(PEER, PEER_DEV))  # 19:14:34.546: he left; the voice stops, Kip stays
    await async_wait_until(_voice(svc, "off"), timeout=5)
    assert first.closed and svc.calls[ROOM].state == "active"
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # 19:14:39.521: he is back, same call
    await async_wait_until(_voice(svc, "on"), timeout=5)  # 19:14:40.117
    second = await _open_voice(svc, voices)

    assert second.memory == MEMORY and second.welcome is False
    assert second.resume == (
        "you: Back again! Is this the leave-and-call-back test, or are you just happy to hear me?\n"
        "caller: Heh. Yeah, now I'm gonna leave. You stay on the line. Okay?\n"
        "you: Got it, I'll be right here, come back whenever you're ready.")
    from plugins.platforms.matrix.rtc.voice_backend import startup_text
    startup = startup_text(second.memory, second.opening, missing=second.welcome, resume=second.resume)
    assert "suggested opening" not in startup and startup.startswith(MEMORY)
    assert "call: resumed" in startup and "the call so far:\nyou: Back again!" in startup
    assert svc.calls[ROOM].voice_sessions == 2
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_resumed_phonic_session_greets_back_from_the_call_so_far_never_with_the_opening():
    from plugins.platforms.matrix.rtc import voice_backend
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice = voice_backend.create("phonic")
    voice._connect, voice._api_key = (lambda url, h: _async(ws)), (lambda: KEY)
    await voice.open("Persona.", memory=MEMORY, opening=OPENING,
                     resume=voice_backend.resume_transcript(FIRST_SESSION))
    config = ws.sent[0]
    assert config["generate_welcome_message"] is True  # it greets him back, in its own words
    prompt = config["system_prompt"]
    assert OPENING not in prompt and "suggested opening" not in prompt
    assert "call: resumed" in prompt and "caller: Heh. Yeah, now I'm gonna leave." in prompt and MEMORY in prompt
    await voice.close()


def test_the_call_so_far_is_bounded_to_its_most_recent_lines():
    from plugins.platforms.matrix.rtc.voice_backend import RESUME_CHARS, RESUME_LINES, resume_transcript
    said = [("user" if i % 2 else "assistant", f"line {i} " + "word " * 60) for i in range(80)]
    text = resume_transcript(said)
    lines = text.split("\n")
    assert len(text) <= RESUME_CHARS and len(lines) <= RESUME_LINES
    assert lines[-1].startswith("caller: line 79 ") and all(len(line) <= 600 for line in lines)
    assert resume_transcript([("assistant", "Hi 🦊"), ("user", "  ")]) == "you: Hi"


def test_a_resume_with_nothing_said_yet_still_never_repeats_the_opening():
    from plugins.platforms.matrix.rtc.voice_backend import startup_text
    text = startup_text(MEMORY, OPENING, resume="")
    assert OPENING not in text and "call: resumed" in text and "the call so far" not in text
    assert startup_text("", OPENING, missing=True, resume="").endswith("brief: missing")
    assert "brief: missing" not in startup_text("", "", missing=True, resume="caller: hi")


def test_the_voice_hint_says_what_a_resumed_call_means():
    from agent.prompt_builder import PLATFORM_HINTS
    hint = PLATFORM_HINTS["voice"]
    assert "'call: resumed'" in hint and "don't open again or repeat anything you already said" in hint
    assert "in your own words and pick up where you left off" in hint
