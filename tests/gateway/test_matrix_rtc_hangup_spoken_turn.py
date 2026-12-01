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


def _cue_capture(runner):
    """The notes the gateway stages for the turn it is preparing (``_set_pending_turn_sidecar_notes``)."""
    staged = []
    runner._set_pending_turn_sidecar_notes = lambda key, notes: staged.append(list(notes))
    return staged


async def _after_call_turn(adapter, turns, runner, spoken, *, final):
    """The spoken turn ends with ``final`` sent to its request (if any); then the after-call turn, prepared by the
    gateway from its restored event: the host notes it staged."""
    if final:
        await adapter.send(ROOM, final, reply_to=REQUEST)
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)
    (wake,) = turns
    staged = _cue_capture(runner)
    await _live(runner, _restored(runner, wake), _result(final_response="[SILENT]"))
    return [note for notes in staged for note in notes]


@pytest.mark.asyncio
async def test_an_unplayed_answer_gives_the_after_call_turn_its_note_once(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)
    await _hang_up(adapter, "hung up")

    notes = await _after_call_turn(adapter, turns, runner, spoken, final="The build passed; two tests are flaky.")

    assert notes == [matrix_adapter.AFTER_CALL_UNPLAYED_NOTE] and posted == []
    assert matrix_adapter.AFTER_CALL_UNPLAYED_NOTE == (
        "The last voice reply wasn\u2019t played because the call ended. Use it with the after-call summary to "
        "decide whether anything still needs to be sent in Matrix.")
    assert adapter.turn_sidecar_note(_restored(runner, turns[0])) is None  # one-shot


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["marker-only", "no-final", "partly-voiced"])
async def test_no_note_without_an_unplayed_substantive_answer(monkeypatch, tmp_path, case):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)
    if case == "partly-voiced":  # the live voice already took part of this answer: it may have been heard
        await adapter.send(ROOM, "Checking the build now.", reply_to=REQUEST)
    await _hang_up(adapter, "hung up")

    final = {"marker-only": "[SILENT]", "no-final": "", "partly-voiced": "It passed."}[case]
    notes = await _after_call_turn(adapter, turns, runner, spoken, final=final)

    assert notes == [] and posted == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["admission-failed", "hook-failure"])
async def test_a_failed_spoken_turns_notice_is_not_an_unplayed_answer(monkeypatch, tmp_path, failure):
    """Its admission committed ``failed`` (recorded on the event by ingress), or the hook reports a failure: the
    held text is the failure notice, so no note claims an unplayed reply; the after-call turn still runs once."""
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    spoken = await _spoken(adapter)
    await _hang_up(adapter, "hung up")
    await adapter.send(ROOM, "The admitted turn failed.", reply_to=REQUEST)
    if failure == "admission-failed":
        spoken._admission_outcome = "failed"
    await adapter.on_processing_complete(
        spoken, ProcessingOutcome.FAILURE if failure == "hook-failure" else ProcessingOutcome.SUCCESS)
    (wake,) = turns
    staged = _cue_capture(runner)
    await _live(runner, _restored(runner, wake), _result(final_response="[SILENT]"))

    assert [n for notes in staged for n in notes] == [] and posted == []


@pytest.mark.asyncio
async def test_a_bare_call_end_gets_no_note(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    adapter._test_call["live"] = False
    await adapter._rtc_call_ended(ROOM, "c1", "hung up", ())
    (wake,) = turns
    staged = _cue_capture(runner)
    await _live(runner, _restored(runner, wake), _result(final_response="[SILENT]"))
    assert [n for notes in staged for n in notes] == []


@pytest.mark.asyncio
async def test_the_after_call_turn_is_queued_behind_the_spoken_turn_never_steered_into_it(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    adapter.gateway_runner = runner
    spoken = await _spoken(adapter)
    key = adapter._event_session_key(spoken)
    adapter._active_sessions[key] = asyncio.Event()  # the spoken turn still holds the session as it completes

    async def no_steer(*_a, **_kw):
        raise AssertionError("the after-call turn was steered into a running turn")
    runner._resolve_busy_steer_or_redirect = no_steer
    await _hang_up(adapter, "hung up")
    await adapter.send(ROOM, "Done.", reply_to=REQUEST)
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)

    queued = adapter._pending_messages.get(key)
    assert turns == [] and queued is not None and queued.text == "call:ended"  # the session's next turn, once
    assert runner._queue_depth(key, adapter=adapter) == 1
    await adapter.on_processing_complete(spoken, ProcessingOutcome.SUCCESS)  # a repeated hook queues nothing more
    assert runner._queue_depth(key, adapter=adapter) == 1 and posted == []


@pytest.mark.asyncio
async def test_an_ordinary_typed_reply_is_delivered(monkeypatch, tmp_path):
    adapter, turns, posted, runner = _rig(monkeypatch, tmp_path)
    adapter._test_call["live"] = False
    await adapter._handle_text_message(ROOM, PEER, "$t", 0.0, {"body": "what time is it?", "msgtype": "m.text"}, {})
    (typed,) = turns

    assert await _live(runner, _restored(runner, typed), _result(final_response="It's six.")) == "It's six."
