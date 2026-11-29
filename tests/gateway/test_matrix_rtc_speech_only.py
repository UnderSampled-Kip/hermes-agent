"""Voice answers are speech-only by default; an explicit text is a purpose-scoped [[send_text]] reply.

The voice turn's answer (anchored to its rtc- request id) reaches Maple only, as the request-correlated tool
result, while that request is live on a call; it is not also posted to Matrix. If the call is gone, it is posted
normally (never silently dropped). When the caller asked for something in writing, the text coordinator starts
its reply with ``[[send_text]]``: the reply (flag removed) is posted in the turn's own chat through the normal
send path, and only after that send succeeds does Maple hear "I sent you a text ...". Typed-chat replies,
approval cards and other notices have no anchor and are posted exactly as before.
"""

import pytest

from gateway.config import Platform
from gateway.platforms.base import ProcessingOutcome, SendResult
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

    def note_room_message(self, room_id, *, author, text):
        pass


def _adapter(live=True, fail_send=False):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    posted, edited = [], []

    async def send_room_message(room_id, content):
        if fail_send:
            raise RuntimeError("homeserver unavailable")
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
                        metadata={"matrix_rtc_voice": {"context": ""}})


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
async def test_an_answer_whose_call_is_gone_is_posted_instead_of_dropped():
    adapter, posted, _ = _adapter(live=False)
    await adapter.send(ROOM, "You have a dentist appointment at three.", reply_to="rtc-1")
    assert posted == [(ROOM, "You have a dentist appointment at three.")]


@pytest.mark.asyncio
async def test_an_explicit_text_is_sent_once_and_confirmed_only_after_delivery():
    adapter, posted, _ = _adapter()
    await adapter.send(ROOM, "[[send_text]] Dentist: Tue 3pm, 12 Elm St.", reply_to="rtc-1")
    assert posted == []  # nothing goes out before the turn is complete
    await adapter.on_processing_complete(_voice_event(), ProcessingOutcome.SUCCESS)
    assert posted == [(ROOM, "Dentist: Tue 3pm, 12 Elm St.")]  # one text, flag removed, normal send path
    final = adapter._rtc.replies[-1]
    assert final[0] == "rtc-1" and "sent you a text" in final[1] and adapter._rtc.done == [("rtc-1", True)]


@pytest.mark.asyncio
async def test_a_failed_text_is_never_reported_as_sent():
    adapter, posted, _ = _adapter(fail_send=True)
    await adapter.send(ROOM, "[[send_text]] Dentist: Tue 3pm.", reply_to="rtc-1")
    await adapter.on_processing_complete(_voice_event(), ProcessingOutcome.SUCCESS)
    final = adapter._rtc.replies[-1][1]
    assert "sent you a text" not in final and "couldn't" in final
    assert adapter._rtc.done == [("rtc-1", False)]


@pytest.mark.asyncio
async def test_typed_replies_approval_cards_and_notices_are_posted_as_before():
    adapter, posted, _ = _adapter()
    await adapter.send(ROOM, "Typed reply to a typed message.", reply_to="$typed-event")
    await adapter.send(ROOM, "⚠️ Approval needed: rm -rf /tmp/x (react ✅ to allow)")
    await adapter.send(ROOM, "Background task finished.")
    assert [t for _r, t in posted] == ["Typed reply to a typed message.", "⚠️ Approval needed: rm -rf /tmp/x (react ✅ to allow)",
                                       "Background task finished."]
    assert adapter._rtc.replies == []


def test_the_voice_note_tells_the_coordinator_replies_are_spoken_and_how_to_send_a_text():
    from plugins.platforms.matrix.rtc import protocol as p
    note = p.voice_request_note("caller: text me the address", call_room=ROOM, participants=[PEER], controller=PEER)
    assert "[[send_text]]" in note and "not posted" in note
