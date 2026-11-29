"""A ring that arrives while Kip's turn is running, a brief that comes after the pickup, and the voice's ``remember``.

2026-11-26 16:23:01 a delegation result's turn was running; 16:23:05.200 the caller's call membership woke the session
(the ring notice). The wake was steered into the running turn (Kip read it at 05.438) and its own processing ended at
once, which the adapter took for "the ring's turn ended without a brief": the gateway picked up at 05.410, unbriefed,
and the voice opened blank. Kip's ``matrix_call answer`` came at 16:23:12.9 (after a ToolSearch fetch of the deferred
tool) and was refused: "No call is ringing". Now a folded ring waits for the turn that took it (or the brief timeout),
and a brief that comes after an unbriefed pickup reaches the voice as silent context.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.platforms.base import MessageEvent, ProcessingOutcome
from tests.gateway.test_matrix_rtc import PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _ring
from tests.gateway.test_matrix_rtc_brief import MEMORY, OPENING, _briefed, _ends_without_brief
from tests.gateway.test_matrix_rtc_handoff import FakeVoice, _HandoffHost, _delegate, _voice_adapter
from tests.gateway.test_matrix_rtc_autoanswer import _svc
from tests.gateway.test_matrix_rtc_speech_only import _adapter, _voice_event
from tests.waiting import async_wait_until


def _ring_event(folded):
    from plugins.platforms.matrix.rtc.call_room import ring_notice
    event = MessageEvent(text=ring_notice("Caller"), source=_voice_event().source, message_id="rtc-ring-abc")
    if folded:
        event._folded_into_running_turn = True
    return event


@pytest.mark.asyncio
async def test_live_16_23_a_ring_steered_into_a_running_turn_waits_for_that_turn():
    adapter, posted, _ = _adapter()
    done = []
    adapter._rtc.ring_turn_done = lambda room, ok: done.append((room, ok))
    await adapter.on_processing_complete(_ring_event(folded=True), ProcessingOutcome.SUCCESS)  # 16:23:05.410
    assert done == []  # not "the ring's turn ended": Kip is reading it inside the running turn
    batch = MessageEvent(text="[ASYNC DELEGATION BATCH COMPLETE]", source=_voice_event().source, message_id="$batch")
    await adapter.on_processing_complete(batch, ProcessingOutcome.SUCCESS)  # that turn ended without a brief
    assert done == [(_voice_event().source.chat_id, True)]
    await adapter.on_processing_complete(batch, ProcessingOutcome.SUCCESS)
    assert len(done) == 1


@pytest.mark.asyncio
async def test_a_ring_that_runs_as_its_own_turn_still_answers_when_it_ends():
    adapter, posted, _ = _adapter()
    done = []
    adapter._rtc.ring_turn_done = lambda room, ok: done.append((room, ok))
    await adapter.on_processing_complete(_ring_event(folded=False), ProcessingOutcome.SUCCESS)
    assert done == [(_voice_event().source.chat_id, True)]


def test_a_steered_or_redirected_event_is_marked_folded():
    from gateway.run_busy import GatewayBusySessionMixin
    runner = SimpleNamespace(_session_state=lambda key: SimpleNamespace(turn=SimpleNamespace(agent=object())))
    event = MessageEvent(text="ring", source=_voice_event().source, message_id="rtc-ring-x")
    GatewayBusySessionMixin._fold_into_running_turn(runner, object(), "k", event)
    assert event._folded_into_running_turn is True


@pytest.mark.asyncio
async def test_a_brief_after_an_unbriefed_pickup_reaches_the_voice_silently():
    host, svc, consumers = _briefed(_ends_without_brief, timeout=0.3)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].state in {"calling", "active"}, timeout=5)
    call = svc.calls[ROOM]
    call.state = "active"
    svc._direct_factory = FakeVoice
    await svc._direct_open(call, call.consumer, "v=0 offer")
    assert call.brief == "turn_without_brief" and call.direct.welcome is True
    assert svc.brief_answer(ROOM, MEMORY, OPENING) is False  # 16:23:13: nothing rings any more
    assert svc.late_brief(ROOM, MEMORY, OPENING) is True
    await async_wait_until(lambda: call.direct.thoughts, timeout=2)
    (delegation, text), = call.direct.thoughts
    assert delegation is None and text.startswith("Your memory of this call has come through now")
    assert MEMORY in text and f"suggested opening: {OPENING}" in text and "brief: missing" not in text
    assert svc.status(ROOM)["brief"] == "kip_late" and svc.late_brief(ROOM, MEMORY, OPENING) is False
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_remember_reaches_kip_with_a_notice_to_answer_briefly():
    from plugins.platforms.matrix.rtc.call_room import QUICK_NOTICE
    adapter, captured = _voice_adapter()
    await adapter._rtc_deliver_voice_request(ROOM, PEER, "Did the cleanup actually run?", request_id="rtc-q",
                                             attributed=False, quick=True)
    (event,) = captured
    head = QUICK_NOTICE.split("{question}")[0]
    assert event.text == head + "Did the cleanup actually run?" and "one or two short sentences" in event.text
    assert "no long tool runs" in event.text and event.message_id == "rtc-q"


@pytest.mark.asyncio
async def test_the_service_passes_remember_on_as_quick_and_dig_in_as_before():
    from tests.gateway.test_matrix_rtc_handoff import _review_service
    host = _HandoffHost()
    _, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    voice = svc.calls[ROOM].direct or None
    await _delegate(svc, "check the disk", "d-1")
    svc.calls[ROOM].direct.q.put_nowait({"type": "delegation", "id": "r-1", "text": "Did it run?", "quick": True})
    await asyncio.sleep(0.05)
    first, second = host.delivered
    assert "quick" not in first and second["quick"] is True and second["text"] == "Did it run?"
    _end_tasks(svc)


def test_the_voice_recalls_with_remember_instead_of_guessing_or_asking():
    from agent.prompt_builder import PLATFORM_HINTS
    hint = PLATFORM_HINTS["voice"]
    assert "fuzzy" not in hint and "something like" not in hint.split("brief: missing")[1][:200]  # no scripted line
    assert "own it lightly and playfully, in your own words, and call remember (or dig in) at once to catch up" in hint
    assert "rather than asking the caller" in hint
    assert "use it whenever you would otherwise guess" in hint and "use remember (or dig in)" in hint
    # GPT-Live has no tools (its delegation is native, which the hint calls dig_in): remember falls back to it, as
    # hang_up does (live 2026-11-28: with "call remember at once", an unbriefed GPT-Live never caught up).
    assert "If you have no remember tool, dig in instead." in hint and "If you have no hang_up tool, dig in" in hint


async def _takes_ring_slowly(svc, room_id):
    """Kip's turn takes the ring up (its processing starts, or it is steered into the running turn) and briefs late."""
    async def later():
        await asyncio.sleep(0.05)
        svc.ring_turn_started(room_id)
        await asyncio.sleep(0.45)  # past the base timeout (0.3), inside the cap (0.8)
        assert svc.brief_answer(room_id, MEMORY, OPENING)
    asyncio.ensure_future(later())


async def _never_taken(svc, room_id):
    pass


async def _taken_never_briefed(svc, room_id):
    asyncio.get_running_loop().call_later(0.05, svc.ring_turn_started, room_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn, brief, waited", [
    (_takes_ring_slowly, "kip", (0.45, 0.8)),       # in hand: rings past the base timeout, Kip's brief answers
    (_never_taken, "timeout", (0.25, 0.45)),        # no turn took it: the base timeout, as before
    (_taken_never_briefed, "timeout", (0.75, 1.0)),  # in hand but no brief: the cap
])
async def test_the_pickup_waits_longer_while_kips_turn_has_the_ring_up_to_the_cap(turn, brief, waited):
    import dataclasses
    host, svc, consumers = _briefed(turn, timeout=0.3)
    svc.config = dataclasses.replace(svc.config, brief_cap_s=0.8)
    start = asyncio.get_running_loop().time()
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].state in {"calling", "active"}, timeout=5)
    took = asyncio.get_running_loop().time() - start
    assert svc.calls[ROOM].brief == brief and waited[0] <= took <= waited[1]
    _end_tasks(svc)


def test_the_default_cap_is_30_s_over_a_20_s_base():
    from plugins.platforms.matrix.rtc import service
    assert (service.BRIEF_TIMEOUT_S, service.BRIEF_CAP_S) == (20.0, 30.0)
    assert service.RTCConfig().brief_cap_s == 30.0


@pytest.mark.asyncio
async def test_the_adapter_tells_the_service_when_a_turn_takes_the_ring():
    adapter, posted, _ = _adapter()
    started = []
    adapter._rtc.ring_turn_started = started.append
    adapter._rtc.ring_turn_done = lambda room, ok: None
    await adapter.on_processing_start(_ring_event(folded=False))
    await adapter.on_processing_complete(_ring_event(folded=True), ProcessingOutcome.SUCCESS)
    room = _voice_event().source.chat_id
    assert started == [room, room]
