"""A spoken request's answer is the voice's only; it is never posted to Matrix.

The voice turn's answer (anchored to its rtc- request id) reaches the voice model only, as the request-correlated
delegation result, while that request is live on a call. If the call is gone it is dropped (it stays in the room
session's history), never mirrored into the room. Typed-chat replies, approval cards and other notices have no
anchor and are posted exactly as before. A spoken turn carries no note: its origin is ``MessageType.VOICE``.
"""

import pytest

from gateway.config import Platform
from gateway.platforms.base import MessageType, ProcessingOutcome, SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from tests.gateway.test_matrix_rtc import ME, PEER

ROOM = "!call-room:example.org"


class _Rtc:
    def __init__(self, live=True):
        self.live, self.replies, self.done = live, [], []

    def note_reply(self, request_id, text):
        self.replies.append((request_id, text))
        return self.live

    def note_turn_complete(self, request_id, ok):
        self.done.append((request_id, ok))


def _adapter(live=True):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    posted, edited = [], []

    async def send_room_message(room_id, content):
        posted.append((room_id, content["body"]))
        return f"$evt{len(posted)}"

    async def send_content_event(room_id, content):
        edited.append((room_id, content))
        return SendResult(success=True, message_id="$edit")

    adapter._send_room_message, adapter._send_content_event = send_room_message, send_content_event
    adapter._rtc = _Rtc(live)
    return adapter, posted, edited


def _voice_event(request_id="rtc-1"):
    source = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="dm", user_id=PEER)
    return MessageEvent(text="what's on my calendar", source=source, message_id=request_id,
                        message_type=MessageType.VOICE)


@pytest.mark.asyncio
async def test_a_live_voice_answer_is_spoken_only_not_posted():
    adapter, posted, _ = _adapter()
    result = await adapter.send(ROOM, "You have a dentist appointment at three.", reply_to="rtc-1")
    await adapter.on_processing_complete(_voice_event(), ProcessingOutcome.SUCCESS)
    assert result.success and posted == []
    assert adapter._rtc.replies == [("rtc-1", "You have a dentist appointment at three.")]
    assert adapter._rtc.done == [("rtc-1", True)]


@pytest.mark.asyncio
async def test_a_streamed_voice_answer_is_followed_without_posting_or_editing_matrix():
    adapter, posted, edited = _adapter()
    first = await adapter.send(ROOM, "You have", reply_to="rtc-1")
    await adapter.edit_message(ROOM, first.message_id, "You have a dentist appointment at three.", finalize=True)
    assert posted == [] and edited == []
    assert [t for _r, t in adapter._rtc.replies] == ["You have", "You have a dentist appointment at three."]


@pytest.mark.asyncio
async def test_an_answer_whose_call_is_gone_is_not_mirrored_into_the_room():
    adapter, posted, edited = _adapter(live=False)
    first = await adapter.send(ROOM, "You have a dentist appointment at three.", reply_to="rtc-1")
    await adapter.edit_message(ROOM, first.message_id, "You have a dentist appointment at three.", finalize=True)
    assert first.success and posted == [] and edited == []


@pytest.mark.asyncio
async def test_a_marker_in_an_answer_is_just_text_for_the_voice():
    adapter, posted, _ = _adapter()
    await adapter.send(ROOM, "[[send_text]] Dentist: Tue 3pm.", reply_to="rtc-1")
    await adapter.on_processing_complete(_voice_event(), ProcessingOutcome.SUCCESS)
    assert posted == [] and adapter._rtc.replies == [("rtc-1", "[[send_text]] Dentist: Tue 3pm.")]


@pytest.mark.asyncio
async def test_typed_replies_approval_cards_and_notices_are_posted_as_before():
    adapter, posted, _ = _adapter()
    await adapter.send(ROOM, "Typed reply to a typed message.", reply_to="$typed-event")
    await adapter.send(ROOM, "⚠️ Approval needed: rm -rf /tmp/x (react ✅ to allow)")
    await adapter.send(ROOM, "Background task finished.")
    assert [t for _r, t in posted] == ["Typed reply to a typed message.", "⚠️ Approval needed: rm -rf /tmp/x (react ✅ to allow)",
                                       "Background task finished."]
    assert adapter._rtc.replies == []


def test_a_spoken_request_is_recognised_by_its_origin_not_by_metadata():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    source = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="dm", user_id=PEER)
    assert MatrixAdapter._is_spoken_request(_voice_event())
    assert not MatrixAdapter._is_spoken_request(MessageEvent(text="typed", source=source, message_id="rtc-1"))
    assert not MatrixAdapter._is_spoken_request(MessageEvent(text="voice note", source=source, message_id="$evt",
                                                             message_type=MessageType.VOICE))


def test_the_voice_path_has_no_note_builder():
    from plugins.platforms.matrix.rtc import protocol as p
    assert not hasattr(p, "voice_request_note") and not hasattr(p, "voice_note_for_event")
