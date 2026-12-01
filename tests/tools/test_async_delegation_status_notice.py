"""delegation.status_after_seconds: a background call still running at the threshold queues ONE status notice.

The clock is controlled (``_StatusTimer``); the units are the real registry dispatches with runners the test releases.
"""

import threading

import pytest

import agent.subagents.background as ad
from terminal_backends.process_registry import process_registry


class ManualTimer:
    """threading.Timer stand-in: records its interval, fires only when the test says so."""

    armed: list["ManualTimer"] = []

    def __init__(self, interval, function, args=()):
        self.interval, self.function, self.args, self.cancelled, self.daemon = interval, function, args, False, False
        ManualTimer.armed.append(self)

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.function(*self.args)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    ad._reset_for_tests()
    ManualTimer.armed = []
    monkeypatch.setattr(ad, "_StatusTimer", ManualTimer)
    _drain()
    yield
    ad._reset_for_tests()
    _drain()


def _drain():
    events = []
    while not process_registry.completion_queue.empty():
        events.append(process_registry.completion_queue.get_nowait())
    return events


def _unit(unit_id, gate, *, session_key="agent:main:matrix:dm:!room:hs", slot_key=None):
    handle = ad.dispatch_async_delegation_batch(
        goals=[f"goal of {unit_id}"], context=None, toolsets=None, role="leaf", model="m", session_key=session_key,
        parent_session_id="parent-sess", runner=lambda: (gate.wait(5), {"results": [{"task_index": 0, "status": "completed",
                                                                                    "summary": "ok"}]})[1],
        delegation_id=unit_id, slot_key=slot_key,
        progress_fn=lambda: (((3, "terminal", None),), True))
    assert handle["status"] == "dispatched", handle
    return handle


def _wait_done(*unit_ids):
    from tests.waiting import wait_until
    wait_until(lambda: all((ad._records.get(u) or {}).get("status") not in ad._LIVE_STATES for u in unit_ids),
               what="units finalized")


def _status(events):
    return [e for e in events if e.get("status_notice")]


def test_default_is_off():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from agent.subagents.config import _get_status_after_seconds
    assert DEFAULT_CONFIG["delegation"]["status_after_seconds"] == 0
    assert _get_status_after_seconds() == 0.0
    assert ad.arm_status_notice("deleg_off", ["deleg_off"], 0) is False
    assert ManualTimer.armed == []


def test_running_at_threshold_queues_exactly_one_interim_notice():
    gate = threading.Event()
    _unit("deleg_a", gate)
    assert ad.arm_status_notice("deleg_a", ["deleg_a"], 600) is True
    assert ad.arm_status_notice("deleg_a", ["deleg_a"], 600) is False  # never re-armed
    (timer,) = ManualTimer.armed
    assert timer.interval == 600
    timer.fire()
    timer.fire()  # a duplicate fire is not a second notice
    (notice,) = _status(_drain())
    assert notice["type"] == "async_delegation" and notice["delegation_id"] == "deleg_a"
    assert notice["session_key"] == "agent:main:matrix:dm:!room:hs" and notice["parent_session_id"] == "parent-sess"
    assert ad.is_interim_delegation_event(notice) and ad.completion_copy_id(notice) == ""
    assert notice["units"][0]["children_activity"][0]["current_tool"] == "terminal"
    assert ad.status_call_running("deleg_a")
    gate.set()
    _wait_done("deleg_a")
    final = [e for e in _drain() if e.get("type") == "async_delegation"]
    assert len(final) == 1 and not final[0].get("status_notice") and final[0]["status"] == "completed"
    assert not ad.status_call_running("deleg_a")


def test_finished_before_threshold_cancels_and_never_notices():
    gate = threading.Event()
    _unit("deleg_b", gate)
    ad.arm_status_notice("deleg_b", ["deleg_b"], 600)
    gate.set()
    _wait_done("deleg_b")
    (timer,) = ManualTimer.armed
    assert timer.cancelled
    ad._status_notice_due("deleg_b")  # a fire that raced the cancel
    assert _status(_drain()) == []


def test_cancelled_call_never_notices():
    gate = threading.Event()
    _unit("deleg_c", gate)
    ad.arm_status_notice("deleg_c", ["deleg_c"], 600)
    with ad._records_lock:  # the stop the runner honours: interrupt, then it returns
        ad._records["deleg_c"]["interrupt_fn"] = gate.set
    assert ad.interrupt_for_session(session_key="agent:main:matrix:dm:!room:hs") == 1
    _wait_done("deleg_c")
    ad._status_notice_due("deleg_c")
    assert _status(_drain()) == []


def test_closed_conversation_never_notices():
    gate = threading.Event()
    _unit("deleg_d", gate)
    ad.arm_status_notice("deleg_d", ["deleg_d"], 600)
    ad.refuse_for_session("closing", session_key="agent:main:matrix:dm:!room:hs")
    ManualTimer.armed[0].fire()
    assert _status(_drain()) == []
    gate.set()
    _wait_done("deleg_d")


def test_grouped_call_has_one_timer_and_one_notice_until_its_last_unit_ends():
    first, second = threading.Event(), threading.Event()
    _unit("deleg_e-1", first)
    _unit("deleg_e-2", second, slot_key="deleg_e-1")
    assert ad.arm_status_notice("deleg_e", ["deleg_e-1", "deleg_e-2"], 600)
    first.set()
    _wait_done("deleg_e-1")
    (timer,) = ManualTimer.armed
    assert not timer.cancelled and ad.status_call_running("deleg_e")  # one unit still runs
    timer.fire()
    (notice,) = _status(_drain())
    assert notice["delegation_id"] == "deleg_e" and [u["delegation_id"] for u in notice["units"]] == ["deleg_e-2"]
    second.set()
    _wait_done("deleg_e-2")
    assert not ad.status_call_running("deleg_e")
