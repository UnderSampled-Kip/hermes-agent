"""The gateway-held pcm voice path logs when each step first happened, so a slow first answer can be timed.

Offline and synthetic: a scripted consumer (``ready``, a pcm ``offer``, caller frames, ``connected``) and a scripted
pcm voice session (model audio, its first line, a delegation) run through the real ``_consume`` / ``_direct_open`` /
``_direct_events`` / ``_handoff`` / ``_direct_result`` / ``_end``. One line per step and one summary with frame counts;
never audio, transcript or brief text. Real timings come from a live call, not from this.
"""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from tests.gateway.test_matrix_rtc import PEER
from tests.gateway.test_matrix_rtc_gpt_live_direct import ROOM, _FakeDirect

MEMORY, OPENING, SAID, ASKED = "we were tidying tests", "hi there", "Hello from the voice", "check the disk"


class _PcmDirect(_FakeDirect):
    MEDIA = "pcm"

    def __init__(self, events):
        super().__init__(events)
        self.audio_in = 0

    async def send_audio(self, pcm):
        self.audio_in += 1


class _Consumer:
    def __init__(self, script):
        self.script, self.pid = script, None

    async def messages(self):
        for message in self.script:
            yield message
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)  # let the voice session's events run before the consumer exits


@pytest.mark.asyncio
async def test_each_step_of_the_voice_path_is_timed_once_without_content(caplog):
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    delivered, to_consumer = [], []

    class Host:
        async def _rtc_deliver_voice_request(self, room_id, user_id, text, **kw):
            delivered.append(kw["request_id"])

        async def _rtc_record_utterance(self, *args):
            pass

        async def _is_dm_room(self, room_id):
            return True

        async def _rtc_call_ended(self, *args):
            pass

    svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
    svc.dispatch_authorized = lambda room_id: True
    svc._participants = lambda call: []
    svc.joined[ROOM] = {"@kip:example.org", PEER}
    direct = _PcmDirect([{"type": "audio", "pcm": b"\x01\x00" * 320}, {"type": "audio", "pcm": b"\x02\x00" * 320},
                         {"type": "transcript", "role": "assistant", "text": SAID, "id": "a1"},
                         {"type": "delegation", "id": "dl-1", "text": ASKED, "spoken": True}])
    svc._direct_factory = lambda: direct
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="outgoing", state="active", voice="on",
                                  memory=MEMORY, opening=OPENING, brief="kip")
    frame = {"type": "audio", "pcm": "AAAA"}
    consumer = call.consumer = _Consumer([{"type": "ready"}, {"type": "offer"}, frame, frame, frame,
                                          {"type": "connected"}])

    async def send_consumer(call, message):
        to_consumer.append(message["type"])
    svc._send_consumer = send_consumer
    caplog.set_level(logging.INFO, logger="plugins.platforms.matrix.rtc.service")

    async def answer_when_handed_off():
        while not delivered:
            await asyncio.sleep(0.01)
        svc.note_reply(delivered[0], "About 15 GB free.")
        svc.note_turn_complete(delivered[0], True)
    helper = asyncio.create_task(answer_when_handed_off())
    await svc._consume(call, consumer)
    await helper

    assert to_consumer[0] == "answer" and to_consumer.count("audio") == 2  # the gateway-held offer/answer, then audio
    assert direct.audio_in == 3 and direct.commentaries == [("dl-1", "About 15 GB free.")]  # correlated result
    lines = [r.getMessage() for r in caplog.records]
    steps = ["consumer_ready", "consumer_offer", "voice_open", "caller_audio_first", "voice_audio_first",
             "voice_said_first", "handoff_first", "result_first", "consumer_connected"]
    for step in steps:
        assert sum(f" {step} at +" in line for line in lines) == 1, step
    assert any("voice_open at +" in line and "memory=yes opening=yes brief=kip" in line for line in lines)
    (summary,) = [line for line in lines if " timing: " in line]
    assert all(f"{step}=+" in summary for step in steps) and summary.endswith("pcm frames in=3 out=2")
    assert not any(text in line for line in lines for text in (MEMORY, OPENING, SAID, ASKED, "15 GB", "AAAA"))
