"""``matrix_call answer``/``status`` are honest about a ring whose caller left (2026-11-26 18:14:53-18:15:05).

18:14:53.650 call 1 ended (everyone else left). 53.802 Alex's membership was active again and 53.903 the gateway
began waiting for Kip's brief on the new ring; 54.649 his membership left (his client hung up). The wait went on: Kip's
``status`` at 59.7 showed call 1's ended record as if current, and his ``answer`` at 18:15:05.429 was taken ("answering
with brief status kip"), the pickup then failed ("there is no ringing call"), and the tool returned call 1's record
merged with a hard-coded "answering": Kip told Alex he had picked up. Now the caller leaving cancels the wait and the
pickup, ``answer`` says they left, and ``status`` shows an ended call as the previous one.
"""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_matrix_rtc import PEER, PEER_DEV, ROOM, _end_tasks, _member_evt
from tests.gateway.test_matrix_rtc_brief import MEMORY, OPENING, _briefed
from tests.waiting import async_wait_until


async def _kip_reads_it(svc, room_id):
    pass  # his turn takes the ring up; he answers 11 s later (below)


def _leave_evt():
    """The caller's call membership retracted (an empty state content for his device)."""
    return _member_evt(PEER, PEER_DEV, content={})


@pytest.mark.asyncio
async def test_live_18_14_54_the_caller_leaving_cancels_the_wait_and_the_pickup():
    host, svc, consumers = _briefed(_kip_reads_it, timeout=5.0)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # 18:14:53.802: he is in a call; the ring waits
    await async_wait_until(lambda: svc.ring_waiting(ROOM), timeout=2)
    await svc.on_member_event(_leave_evt())  # 18:14:54.649: his membership left
    await async_wait_until(lambda: not svc.ring_waiting(ROOM), timeout=2)
    await asyncio.sleep(0.05)
    assert ROOM not in svc.calls and consumers == []  # nothing was picked up
    assert svc.brief_answer(ROOM, MEMORY, OPENING) is False  # 18:15:05: no ring takes the brief
    assert svc.answer_refusal(ROOM).startswith("The caller left ") and "not picked up" in svc.answer_refusal(ROOM)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_another_device_of_the_caller_still_in_the_call_keeps_the_ring():
    host, svc, consumers = _briefed(_kip_reads_it, timeout=5.0)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: svc.ring_waiting(ROOM), timeout=2)
    svc.members[ROOM][(PEER, "OTHERDEV")] = SimpleNamespace(user_id=PEER, active=lambda: True)
    svc._caller_left_ring(ROOM)
    assert svc.ring_waiting(ROOM)
    assert svc.brief_answer(ROOM, MEMORY, OPENING)
    _end_tasks(svc)


def _tool(monkeypatch, rtc):
    import plugins.platforms.matrix.tools as T
    import tools.send_message_tool as smt
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    runner, adapter = SimpleNamespace(_gateway_loop=loop), SimpleNamespace(_rtc=rtc)
    monkeypatch.setattr(smt, "_live_adapter", lambda platform, **kw: (runner, adapter))
    env = {"HERMES_SESSION_PLATFORM": "matrix", "HERMES_SESSION_CHAT_ID": ROOM, "HERMES_SESSION_USER_ID": PEER}
    monkeypatch.setattr(T, "get_session_env", lambda name, default="": env.get(name, default))
    return T.matrix_call, loop


class _Rtc:
    """The call service after 18:14:54: call 1's ended record, no ring waiting, the caller gone."""
    me = ("@kip:x", "KIPDEV")

    def __init__(self, waiting=False, missed=True):
        self.waiting, self.missed = waiting, missed

    def brief_answer(self, room_id, memory, opening):
        return self.waiting

    def late_brief(self, room_id, memory, opening):
        return False

    def ring_waiting(self, room_id):
        return self.waiting

    def answer_refusal(self, room_id):
        return ("The caller left 11 s ago, before you answered; the call was not picked up." if self.missed
                else "No call is ringing for you to answer in this room.")

    def status(self, room_id):
        return {"call_id": "09273abb", "state": "ended", "direction": "incoming", "mode": "compatibility",
                "ended_reason": "everyone else left", "brief": "kip"}


def test_live_18_15_05_answer_after_the_caller_left_says_so_and_claims_no_pickup(monkeypatch):
    call, loop = _tool(monkeypatch, _Rtc())
    try:
        out = json.loads(call({"action": "answer", "memory": MEMORY, "opening": OPENING}))
        assert "caller left 11 s ago" in out["error"] and "not picked up" in out["error"]
        assert "answering" not in json.dumps(out) and "state" not in out
        status = json.loads(call({"action": "status"}))  # 18:14:59: call 1 is the previous call, not the current one
        assert status["state"] == "idle" and status["previous_call"] == {"direction": "incoming",
                                                                          "ended_reason": "everyone else left"}
        assert "caller left" in status["missed"]
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_an_answer_that_a_waiting_ring_takes_carries_no_earlier_calls_fields(monkeypatch):
    call, loop = _tool(monkeypatch, _Rtc(waiting=True, missed=False))
    try:
        assert json.loads(call({"action": "status"}))["state"] == "ringing"
        out = json.loads(call({"action": "answer", "memory": MEMORY, "opening": OPENING}))
        assert out == {"state": "answering", "direction": "incoming", "mode": None, "ended_reason": None, "brief": "kip"}
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_no_ring_and_no_missed_call_is_the_plain_refusal(monkeypatch):
    call, loop = _tool(monkeypatch, _Rtc(missed=False))
    try:
        out = json.loads(call({"action": "answer"}))
        assert "No call is ringing" in out["error"]
        assert "missed" not in json.loads(call({"action": "status"}))
    finally:
        loop.call_soon_threadsafe(loop.stop)
