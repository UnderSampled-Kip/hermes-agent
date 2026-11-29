"""A voice delegation's result is every user-facing text of Kip's turn, in order, and says what was texted to the room.

2026-11-26 15:01: Phonic dig_in 1106cde7. Kip's claude_code turn wrote a long factual answer, then a tool call, then a
one-line closer. Text before a tool call is its own message (``interim_assistant_callback``), sent to the room without
the request's id, so it was posted to Matrix and never reached the voice; the closer (129 chars) was the whole result,
and the voice reconstructed the facts. Now each text of the turn is a segment of the answer (Matrix posting unchanged),
and whatever the turn posted to the room during the call is a structured ``texted_the_caller`` item of the result, so
the voice tells the caller (who often does not see texts mid-call). Same result for Phonic (``tool_call_output``) and
GPT-Live (``delegation.context.append``): the service builds it once.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.platforms.base import ProcessingOutcome
from tests.gateway.test_matrix_rtc_speech_only import ROOM, _adapter, _voice_event

FACTS = ("The disk has 212 GB free of 1 TB.\nThe largest folder is ~/.cache at 61 GB, mostly pip and uv wheels; "
         "clearing it is safe.")
CLOSER = "Want me to clear the cache now? Just say the word."  # the 129-char closer's role


class _Direct:
    def __init__(self):
        self.results, self.quiet = [], []

    async def commentary(self, delegation_id, text):
        self.results.append((delegation_id, text))

    async def thinking(self, text, delegation_id=None):
        self.quiet.append(text)


def _live(request_id="rtc-1"):
    """The adapter on a real call service with one live call waiting for ``request_id`` (delegation ``1106cde7``)."""
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    adapter, posted, edited = _adapter()
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller="@s:x", direction="incoming", state="active", voice="on")
    call.direct, call.pending[request_id] = _Direct(), "1106cde7"
    adapter._rtc = svc
    return adapter, svc, call, posted


async def _settle(call):
    for _ in range(20):
        await asyncio.sleep(0)
    await asyncio.gather(*call.tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_live_15_01_the_facts_before_a_tool_call_reach_the_voice_with_the_closer():
    adapter, svc, call, posted = _live()
    event = _voice_event()
    await adapter.on_processing_start(event)
    await adapter.send(ROOM, FACTS)  # interim commentary: posted on its own, no reply_to (as at 15:01:13)
    await adapter.send(ROOM, CLOSER, reply_to="rtc-1")  # the final: the voice's
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await _settle(call)
    assert posted == [(ROOM, FACTS)]  # Matrix posting unchanged: the commentary posted, the final spoken
    (delegation, result), = call.direct.results
    assert delegation == "1106cde7"
    assert json.loads(result) == {"answer": f"{FACTS}\n\n{CLOSER}",
                                  "texted_the_caller": ["The disk has 212 GB free of 1 TB."]}


@pytest.mark.asyncio
async def test_two_spoken_messages_are_two_segments_and_an_edit_replaces_its_own():
    adapter, svc, call, posted = _live()
    event = _voice_event()
    await adapter.on_processing_start(event)
    first = await adapter.send(ROOM, "212 GB", reply_to="rtc-1")
    await adapter.edit_message(ROOM, first.message_id, "212 GB free.", finalize=True)  # streamed
    await adapter.send(ROOM, CLOSER, reply_to="rtc-1")
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await _settle(call)
    assert posted == [] and call.direct.results == [("1106cde7", f"212 GB free.\n\n{CLOSER}")]  # plain: nothing texted


@pytest.mark.asyncio
async def test_a_matrix_messages_send_during_the_call_is_told_to_the_voice_not_spoken_as_the_answer():
    adapter, svc, call, posted = _live()
    event = _voice_event()
    await adapter.on_processing_start(event)
    await adapter.send(ROOM, "https://example.org/booking/4411\nTable for two, 19:30", metadata={"matrix_messages_send": True})
    await adapter.send(ROOM, "Booked it for half seven.", reply_to="rtc-1")
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await _settle(call)
    assert posted == [(ROOM, "https://example.org/booking/4411\nTable for two, 19:30")]
    assert json.loads(call.direct.results[0][1]) == {"answer": "Booked it for half seven.",
                                                     "texted_the_caller": ["https://example.org/booking/4411"]}


@pytest.mark.asyncio
async def test_a_file_posted_during_the_call_is_told_to_the_voice(tmp_path):
    adapter, svc, call, posted = _live()
    picture = tmp_path / "receipt.png"
    picture.write_bytes(b"\x89PNG")

    async def upload_and_send(*args, **kwargs):
        from gateway.platforms.base import SendResult
        return SendResult(success=True, message_id="$img")
    adapter._upload_and_send = upload_and_send
    event = _voice_event()
    await adapter.on_processing_start(event)
    await adapter._send_local_file(ROOM, str(picture), "m.image", caption="the receipt")
    await adapter.send(ROOM, "Sent you the receipt.", reply_to="rtc-1")
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await _settle(call)
    assert json.loads(call.direct.results[0][1])["texted_the_caller"] == ["an image: receipt.png (the receipt)"]


@pytest.mark.asyncio
async def test_after_the_turn_room_posts_are_not_attributed_to_it():
    adapter, svc, call, posted = _live()
    event = _voice_event()
    await adapter.on_processing_start(event)
    await adapter.send(ROOM, "All done.", reply_to="rtc-1")
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    await adapter.send(ROOM, "an unrelated later message")
    await _settle(call)
    assert call.direct.results == [("1106cde7", "All done.")] and not call.texted


def test_the_voice_hint_says_to_mention_texts_out_loud():
    from agent.prompt_builder import PLATFORM_HINTS
    hint = PLATFORM_HINTS["voice"]
    assert "texted_the_caller" in hint and "say so out loud right away" in hint and "without reading it out" in hint


@pytest.mark.asyncio
async def test_gpt_live_gets_the_same_structured_result():
    """GPT-Live's result is ``delegation.context.append`` on ``speakable`` of the same text (chunked)."""
    from plugins.platforms.matrix.rtc.gpt_live_direct import DirectGptLive
    sent = []
    live = DirectGptLive(credentials=lambda: {})

    async def send(event):
        sent.append(event)
    live._send = send
    result = json.dumps({"answer": f"{FACTS}\n\n{CLOSER}", "texted_the_caller": ["The disk has 212 GB free of 1 TB."]})
    await live.commentary("item_1", result)
    assert "".join(e["content"][0]["text"] for e in sent) == result
    assert {(e["type"], e["channel"], e["delegation_item_id"]) for e in sent} == {
        ("delegation.context.append", "speakable", "item_1")}
