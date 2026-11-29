"""The call-start brief: Kip writes what the voice should know for this call and what it says first.

Outbound, it is the arguments of his own ``matrix_call`` start. Inbound, the call event (a ring, or the caller's call
membership) wakes the room's session for one turn (a ``[call_ringing]`` gateway notice), in which he answers with ``matrix_call``
answer, memory and opening; the gateway then answers the call. If that turn fails, ends without a brief or outlasts
the brief timeout, the gateway answers with the session instructions alone and says why in the call's structured
``brief`` status. The voice gets the memory and a "suggested opening:" field as its startup data and a standing rule
in its instructions; it decides itself when and how to open (nothing pushes speech at pickup).
"""

import asyncio
import dataclasses
import json
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_matrix_rtc import PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _ring
from tests.gateway.test_matrix_rtc_autoanswer import _RoomHost, _svc
from tests.gateway.test_matrix_rtc_handoff import FakeVoice
from tests.waiting import async_wait_until
from agent.prompt_builder import PLATFORM_HINTS

MEMORY = "Earlier today Alex asked about the disk; it has 212 GB free."
OPENING = "Hi Alex, the disk has room."


class _BriefHost(_RoomHost):
    """Kip's room session as the ring wakes it: ``turn`` is what his one turn does with the call service."""

    def __init__(self, turn, **kw):
        super().__init__(**kw)
        self.turn, self.wakes, self.svc = turn, [], None

    async def _rtc_ring_wake(self, room_id, user_id):
        self.wakes.append((room_id, user_id))
        await self.turn(self.svc, room_id)


def _briefed(turn, timeout=2.0):
    host = _BriefHost(turn)
    svc, consumers = _svc(host)
    svc.config = dataclasses.replace(svc.config, brief_timeout_s=timeout)
    host.svc = svc
    return host, svc, consumers


async def _kip_answers(svc, room_id):
    async def later():  # his turn runs after the wake is admitted
        await asyncio.sleep(0.05)
        assert svc.brief_answer(room_id, MEMORY, OPENING)
        svc.ring_turn_done(room_id, True)  # and the turn then ends: the brief stands
    asyncio.ensure_future(later())


@pytest.mark.asyncio
async def test_the_call_wakes_kip_once_and_his_brief_answers_it():
    host, svc, consumers = _briefed(_kip_answers)
    await _ring(svc)  # his call membership, then the ring: one wake, one join
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].state in {"calling", "active"}, timeout=5)
    call = svc.calls[ROOM]
    assert host.wakes == [(ROOM, PEER)] and len(consumers) == 1
    assert (call.memory, call.opening, call.brief) == (MEMORY, OPENING, "kip")
    assert svc.status(ROOM)["brief"] == "kip"
    svc._direct_factory = FakeVoice
    await svc._direct_open(call, call.consumer, "v=0 offer")
    assert (call.direct.memory, call.direct.opening) == (MEMORY, OPENING)  # startup data: the voice decides
    _end_tasks(svc)


async def _silent(svc, room_id):
    pass


async def _ends_without_brief(svc, room_id):
    asyncio.get_running_loop().call_later(0.05, svc.ring_turn_done, room_id, True)


async def _fails(svc, room_id):
    asyncio.get_running_loop().call_later(0.05, svc.ring_turn_done, room_id, False)


async def _not_admitted(svc, room_id):
    raise RuntimeError("session busy")


@pytest.mark.asyncio
@pytest.mark.parametrize("turn, status", [(_silent, "timeout"), (_ends_without_brief, "turn_without_brief"),
                                          (_fails, "turn_failed"), (_not_admitted, "turn_failed")])
async def test_without_a_brief_the_call_is_answered_with_the_instructions_alone(turn, status):
    host, svc, consumers = _briefed(turn, timeout=0.3)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].state in {"calling", "active"}, timeout=5)
    call = svc.calls[ROOM]
    assert (call.memory, call.opening, call.brief) == ("", "", status) and len(consumers) == 1
    svc._direct_factory = FakeVoice
    await svc._direct_open(call, call.consumer, "v=0 offer")
    assert (call.direct.memory, call.direct.opening) == ("", "")
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_late_brief_finds_nothing_waiting():
    host, svc, consumers = _briefed(_silent, timeout=0.1)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: ROOM in svc.calls, timeout=5)
    assert not svc.brief_answer(ROOM, MEMORY, OPENING) and svc.calls[ROOM].brief == "timeout"
    call = svc.calls[ROOM]
    call.state, svc._direct_factory = "active", FakeVoice
    await svc._direct_open(call, call.consumer, "v=0 offer")
    assert call.direct.welcome is True and (call.direct.memory, call.direct.opening) == ("", "")  # greets on its own
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_an_outgoing_call_carries_the_brief_of_kips_start():
    host, svc, consumers = _briefed(_silent)
    await svc.start_call(ROOM, requested_by=PEER, memory=MEMORY, opening=OPENING)
    call = svc.calls[ROOM]
    assert (call.memory, call.opening, call.brief) == (MEMORY, OPENING, "kip") and not host.wakes
    svc._direct_factory = FakeVoice
    await svc._direct_open(call, call.consumer, "v=0 offer")
    assert (call.direct.memory, call.direct.opening) == (MEMORY, OPENING)
    assert PLATFORM_HINTS["voice"] in call.direct.instructions  # Hermes's assembly for the voice platform
    assert call.direct.welcome is False  # briefed: the opening is Kip's
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_the_brief_is_bounded():
    from plugins.platforms.matrix.rtc import service as S
    host, svc, consumers = _briefed(_silent)
    await svc.start_call(ROOM, requested_by=PEER, memory="m" * 9000, opening="o" * 2000)
    call = svc.calls[ROOM]
    assert len(call.memory) == S.MAX_MEMORY_CHARS and len(call.opening) == S.MAX_OPENING_CHARS
    _end_tasks(svc)


def test_matrix_call_answer_briefs_the_waiting_ring_on_the_gateway_loop(monkeypatch):
    import plugins.platforms.matrix.tools as T
    import tools.send_message_tool as smt
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        briefs = []

        class Rtc:
            def brief_answer(self, room_id, memory, opening):
                briefs.append((asyncio.get_running_loop(), room_id, memory, opening))
                return len(briefs) == 1

            def status(self, room_id):
                return {"state": "ringing", "direction": "incoming", "mode": "matrix_2_0", "brief": "none"}

            def late_brief(self, room_id, memory, opening):
                late.append((asyncio.get_running_loop(), room_id, memory, opening))
                return False  # no call picked up without a brief either

        late = []
        runner, adapter = SimpleNamespace(_gateway_loop=loop), SimpleNamespace(_rtc=Rtc())
        monkeypatch.setattr(smt, "_live_adapter", lambda platform, **kw: (runner, adapter))
        env = {"HERMES_SESSION_PLATFORM": "matrix", "HERMES_SESSION_CHAT_ID": ROOM, "HERMES_SESSION_USER_ID": PEER}
        monkeypatch.setattr(T, "get_session_env", lambda name, default="": env.get(name, default))
        out = json.loads(T.matrix_call({"action": "answer", "memory": MEMORY, "opening": OPENING}))
        assert out["state"] == "answering" and out["brief"] == "kip"
        assert briefs == [(loop, ROOM, MEMORY, OPENING)]  # the ring's future belongs to the gateway loop
        assert "error" in json.loads(T.matrix_call({"action": "answer"}))  # nothing waits for a second brief
        assert late == [(loop, ROOM, "", "")]  # it was offered to a call answered without one, on the gateway loop
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_the_tool_schema_carries_the_brief_and_no_prose_of_ours_reaches_the_voice():
    from plugins.platforms.matrix.tools import MATRIX_CALL_SCHEMA
    props = MATRIX_CALL_SCHEMA["parameters"]["properties"]
    assert props["action"]["enum"] == ["start", "answer", "hangup", "status"]
    assert {"memory", "opening"} <= set(props)
    from plugins.platforms.matrix.rtc import gpt_live_direct as d
    from plugins.platforms.matrix.rtc.voice_backend import startup_text
    assert startup_text(MEMORY, OPENING) == f"{MEMORY}\n\nsuggested opening: {OPENING}"
    assert startup_text("", "") == "" and startup_text("", OPENING) == f"suggested opening: {OPENING}"
    assert startup_text("", "", missing=True) == "brief: missing"  # the fact the voice hint greets on
    assert d.session_json("Base.", startup_text(MEMORY, OPENING))["initial_items"] == [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": startup_text(MEMORY, OPENING)}]}]
