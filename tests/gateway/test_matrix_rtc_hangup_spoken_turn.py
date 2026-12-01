"""A call that ends while one of its spoken requests is still in its turn: the call's end waits for that turn.

Live 2026-12-01 18:08: the voice handed off UnderSampled's closing words (``rtc-…``, 18:08:31.9), he hung up (the call
ended 18:08:40.8), and the ``call:ended`` wake was steered into the spoken turn still running. That turn's opener had no
reply rule (``reply_expected`` unknown), so its bare ``[SILENT]`` became the "needed a reply" warning, which the adapter
held as the unspoken answer and posted to the room. Now the spoken request's reply is released when its own call ends
(no voice waits for it), the call's end runs as its own turn after the spoken turn settles, and nothing of the spoken
turn is posted on its own: its answer is in the session for the after-call turn.

Driven through the real Matrix adapter (spoken request, hang-up, processing hooks, sends), the native envelope the
gateway admits and restores the turn from, and the gateway's real final shaping with a fake agent result.
"""
import asyncio

import pytest

import plugins.platforms.matrix.adapter as matrix_adapter
from gateway.platforms.base import MessageEvent, ProcessingOutcome
from gateway.platforms.event import MessageType
from gateway.run_turn import _unexpected_silence_reply
from tests.gateway.test_gateway_silence_tokens import _runner
from tests.gateway.test_matrix_rtc_call_room import ROOM, _matrix_adapter
from tests.gateway.test_matrix_rtc import PEER
from tests.gateway.test_platform_allow_silence import _live, _result

REQUEST = "rtc-0123456789abcdef0123456789abcdef"


async def _spoken(adapter, request_id=REQUEST):
    """The spoken request the real adapter dispatches for a voice handoff, and its turn started."""
    turns = adapter._test_turns
    await adapter._rtc_deliver_voice_request(ROOM, PEER, "okay, I'll let you go", request_id=request_id, attributed=True)
    spoken = turns.pop()
    assert spoken.message_type == MessageType.VOICE and spoken.message_id == request_id and spoken.reply_expected is None
    await adapter.on_processing_start(spoken)
    return spoken


async def _hang_up(adapter, reason):
    """The call service ends call c1 with REQUEST still in its turn (``_end``: ``waiting``)."""
    adapter._test_call["live"] = False
    await adapter._rtc_call_ended(ROOM, "c1", reason, (REQUEST,))


def _rig(monkeypatch, tmp_path, *, allow_silent=True):
    adapter, _receipts, turns = _matrix_adapter()
    adapter._test_turns = turns
    adapter.config.extra["allow_silent_replies"] = allow_silent
    call = adapter._test_call = {"live": True}  # the call service's view: a connected call holds the room
    adapter._rtc.holding = lambda room_id: call["live"] and room_id == ROOM
    adapter._rtc.note_reply = lambda request_id, text, segment="": call["live"]  # True: the live voice took it
    adapter._rtc.note_texted = lambda request_id, first: call["live"]
    adapter._rtc.note_turn_complete = lambda request_id, ok: None
    posted = []

    async def room_message(room_id, content):
        if not str(content.get("body")).startswith("📬 No home channel"):  # the gateway's first-run tip, not the turn's
            posted.append(content.get("body"))
        return "$posted"
    adapter._text_batch_delay_seconds = 0  # a typed text is its own turn at once
    adapter._send_room_message = room_message
    runner = _runner(monkeypatch, tmp_path)
    runner._is_user_authorized = lambda _source, **_kw: True
    runner._delivery_adapter_for = lambda source, **_kw: adapter  # the Matrix bot that received the turn answers it
    return adapter, turns, posted, runner


def _restored(runner, event):
    """The turn's event as the gateway executes it: captured into the native envelope and restored from it."""
    from gateway.session_envelope import restore_native, snapshot_native
    restored = restore_native(snapshot_native(runner, event), runner)
    assert restored is not event and restored.message_id == event.message_id
    return restored


@pytest.mark.asyncio
async def test_live_18_08_hang_up_during_a_spoken_turn_leaves_no_warning_and_one_after_call_turn(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)

    await _hang_up(adapter, "everyone else left")

    response = await _live(runner, _restored(runner, spoken), _result(final_response="[SILENT]"))
    assert response == ""  # no "needed a reply" warning for an answer no voice waits for
    assert turns == []  # the call's end does not join the spoken turn still running

    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)
    await asyncio.sleep(0.1)
    (wake,) = turns
    assert wake.text == "call:ended" and wake.reply_expected is False
    assert posted == []


@pytest.mark.asyncio
async def test_a_substantive_answer_after_hang_up_is_kept_for_the_after_call_turn_not_posted_alone(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)
    await _hang_up(adapter, "hung up")

    response = await _live(runner, _restored(runner, spoken), _result(final_response="The build passed."))
    assert response == "The build passed."  # the turn's answer stands (in its session); the send is the adapter's
    await adapter.send(ROOM, response, reply_to=REQUEST)  # the final, anchored to the spoken request
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)
    await asyncio.sleep(0.1)

    assert posted == [] and [t.text for t in turns] == ["call:ended"]


@pytest.mark.asyncio
async def test_while_its_call_waits_a_spoken_request_still_needs_a_reply(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)

    response = await _live(runner, _restored(runner, spoken), _result(final_response="[SILENT]"))

    assert response == _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_a_typed_message_that_may_need_a_reply_keeps_the_obligation(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path, allow_silent=False)
    spoken = await _spoken(adapter)
    await _hang_up(adapter, "hung up")
    await adapter._handle_text_message(ROOM, PEER, "$typed", 0.0, {"body": "and what about the deploy?",
                                                                   "msgtype": "m.text"}, {})
    assert turns[-1].reply_expected is None  # typed after the call: dispatched (it may join the spoken turn)

    response = await _live(runner, _restored(runner, spoken), _result(final_response="[SILENT]"))
    assert response == _unexpected_silence_reply()
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)
    await asyncio.sleep(0.1)
    assert turns[-1].text == "call:ended" and turns[-1].reply_expected is None  # the after-call turn inherits the ask


@pytest.mark.asyncio
async def test_only_the_ended_calls_own_requests_are_released(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    other = await _spoken(adapter, "rtc-fedcba9876543210fedcba9876543210")  # not one of the ended call's requests
    await _hang_up(adapter, "hung up")
    assert [t.text for t in turns] == ["call:ended"]  # nothing of that call is running: the call's end runs now

    response = await _live(runner, _restored(runner, other), _result(final_response="[SILENT]"))
    assert response == _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_a_spoken_turn_still_running_after_the_bound_gets_the_calls_end_and_posts_as_before(monkeypatch, tmp_path):
    monkeypatch.setattr(matrix_adapter, "AFTER_CALL_WAIT_S", 0.05)
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)
    await _hang_up(adapter, "hung up")
    await asyncio.sleep(0.2)
    assert [t.text for t in turns] == ["call:ended"]  # not held indefinitely: it joins the long turn

    await adapter.send(ROOM, "Still working: the tests are half done.", reply_to=REQUEST)
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)
    assert posted == ["Still working: the tests are half done."] and len(turns) == 1


@pytest.mark.asyncio
async def test_an_ordinary_typed_reply_is_delivered(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    adapter._test_call["live"] = False
    await adapter._handle_text_message(ROOM, PEER, "$t", 0.0, {"body": "what time is it?", "msgtype": "m.text"}, {})
    (typed,) = turns

    assert await _live(runner, _restored(runner, typed), _result(final_response="It's six.")) == "It's six."
