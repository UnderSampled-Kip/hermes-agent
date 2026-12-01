"""A fresh GPT-Live direct call says Kip's prepared opening once its voice session and media are both up.

Approved 2026-12-01: the ``matrix_call`` opening goes to the voice as one trusted gateway cue on ``speakable`` (the
shape that made the voice speak on a quiet line in the 2026-12-01 fixture), instead of a startup request it did not
reliably follow. Driven through the real call service and the real direct backend, with the call creation and the
sideband mocked at the protocol (no credential, no provider traffic): readiness in either order, the exact payload,
once, never after the caller was heard, during a handoff, after hang-up or on a resumed session.
"""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import gpt_live_direct as d
from tests.gateway.test_matrix_rtc import PEER, ROOM
from tests.gateway.test_matrix_rtc_gpt_live_direct import CREDS, _Http

OPENING = "Hi UnderSampled, about the backup drive."
CUE = {"type": "session.context.append", "channel": "speakable", "content": [
    {"type": "input_text", "text": "Tell the user the following now, as your opening line on this call: "
                                   '"Hi UnderSampled, about the backup drive."'}]}


class _Sideband:
    """The call's sideband, open until closed: the test feeds it V3 events."""

    def __init__(self):
        self.sent, self.queue, self.closed = [], asyncio.Queue(), False

    async def send_str(self, data):
        if self.closed:
            raise ConnectionError("sideband closed")
        self.sent.append(json.loads(data))

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.queue.get()
        if event is None:
            raise StopAsyncIteration
        return SimpleNamespace(data=json.dumps(event))

    async def close(self):
        self.closed = True
        self.queue.put_nowait(None)

    def feed(self, *events):
        for event in events:
            self.queue.put_nowait(event)

    def cues(self):
        return [e for e in self.sent if e.get("type") == "session.context.append" and e.get("channel") == "speakable"]


async def _call(*, opening=OPENING, memory="We were on the disk.", resume=False):
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig

    class Host:
        async def _rtc_deliver_voice_request(self, room_id, user_id, text, **kw):
            pass

        async def _rtc_record_utterance(self, *args):
            pass

        async def _is_dm_room(self, room_id):
            return True

    svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
    svc.dispatch_authorized = lambda room_id: True
    svc._participants = lambda call: []
    svc.joined[ROOM] = {"@kip:example.org", PEER}
    sideband = _Sideband()
    http = _Http(ws=sideband)
    svc._direct_factory = lambda: d.DirectGptLive(http_factory=lambda: http, credentials=lambda: dict(CREDS))
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on",
                                  memory=memory, opening=opening, brief="kip")
    if resume:  # a later voice session of the same call (the caller dropped and came back)
        call.voice_sessions, call.said = 1, [("assistant", "Hi UnderSampled.")]
    consumer = call.consumer = SimpleNamespace()
    sent_to_consumer = []

    async def send_consumer(call, message):
        sent_to_consumer.append(message)
    svc._send_consumer = send_consumer
    await svc._direct_open(call, consumer, "v=0 offer")
    return svc, call, sideband, http


async def _connected(svc, call):
    """The consumer's media connected (its ``connected`` message, through the real consumer loop)."""
    consumer = call.consumer

    async def messages():
        yield {"type": "connected"}
        await asyncio.sleep(3600)
    consumer.messages = messages
    task = asyncio.create_task(svc._consume(call, consumer))
    call.tasks.append(task)
    await asyncio.sleep(0.05)


async def _settle():
    await asyncio.sleep(0.05)


async def _done(svc, call):
    for task in call.tasks:
        task.cancel()
    await svc._release(call)


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["session-then-media", "media-then-session"])
async def test_the_prepared_opening_is_said_once_when_session_and_media_are_up(order, caplog):
    caplog.set_level(logging.DEBUG)
    svc, call, sideband, http = await _call()
    (_url, body, _headers), = http.posts
    startup = body["session"]["initial_items"][0]["content"][0]["text"]
    assert OPENING not in startup and "Speak first" not in startup and startup == "We were on the disk."

    if order == "session-then-media":
        sideband.feed({"type": "session.started"})
        await _settle()
        assert sideband.cues() == []  # media not up yet
        await _connected(svc, call)
    else:
        await _connected(svc, call)
        assert sideband.cues() == []  # the voice session has not started
        sideband.feed({"type": "session.started"})
        await _settle()
    assert sideband.cues() == [CUE]

    sideband.feed({"type": "session.updated"})  # started again, and media reconnected: still once
    await _connected(svc, call)
    assert sideband.cues() == [CUE] and "opening_cue at +" in caplog.text
    assert OPENING not in caplog.text  # the line is never logged
    await _done(svc, call)


@pytest.mark.asyncio
@pytest.mark.parametrize("heard", ["input_transcript.added", "turn.created-user", "turn.done-user"])
async def test_no_opening_once_the_caller_was_heard(heard):
    svc, call, sideband, _ = await _call()
    event = {"input_transcript.added": {"type": "input_transcript.added", "delta": "hel"},
             "turn.created-user": {"type": "turn.created", "turn": {"role": "user", "id": "t1"}},
             "turn.done-user": {"type": "turn.done", "turn": {"role": "user", "transcript": "hello?", "id": "t1"}}}[heard]
    sideband.feed({"type": "session.started"}, event)
    await _settle()
    await _connected(svc, call)

    assert sideband.cues() == [] and "opening_skipped" in call.marks
    await _done(svc, call)


@pytest.mark.asyncio
async def test_no_opening_while_a_request_is_being_handed_off():
    svc, call, sideband, _ = await _call()
    call.pending["rtc-x"] = "dl-1"
    sideband.feed({"type": "session.started"})
    await _settle()
    await _connected(svc, call)

    assert sideband.cues() == []
    await _done(svc, call)


@pytest.mark.asyncio
async def test_no_opening_after_hang_up():
    svc, call, sideband, _ = await _call()
    sideband.feed({"type": "session.started"})
    await _settle()
    call.state = "ended"  # hung up before the media connected
    call.voice_ready.add("media")
    await svc._greet_when_ready(call, call.direct)

    assert sideband.cues() == []
    await _done(svc, call)


@pytest.mark.asyncio
async def test_a_resumed_session_and_a_call_without_an_opening_stay_quiet():
    for kwargs in ({"resume": True}, {"opening": ""}):
        svc, call, sideband, http = await _call(**kwargs)
        sideband.feed({"type": "session.started"})
        await _settle()
        await _connected(svc, call)
        assert sideband.cues() == [], kwargs
        await _done(svc, call)


@pytest.mark.asyncio
async def test_a_backend_without_the_cue_is_untouched():
    """Phonic (or any backend without ``opening_cue``) opens as it always has."""
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    call = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on", opening=OPENING)
    call.direct, call.voice_ready = SimpleNamespace(), {"session", "media"}
    await svc._greet_when_ready(call, call.direct)
    assert "opening_cue" not in call.marks and "opening_skipped" not in call.marks
