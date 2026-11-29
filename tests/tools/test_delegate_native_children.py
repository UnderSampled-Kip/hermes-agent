"""Delegated children on a native runtime (Claude Code, Codex): the runtime owns the turn, so steering a child and
ending its work go through the runtime's session, never Hermes' own loop."""
import json
import threading
import time
import types
from unittest.mock import MagicMock, patch

import pytest

import agent.agent_runtime as nr
from agent.agent_runtime import Fate, released_runtime_count
from agent.native_runtime_host import NativeRuntime
from agent.interrupt_control import InterruptControlMixin
from tools.delegate_tool import _register_subagent, _unregister_subagent, delegate_task, steer_subagent
from tools.delegate_tool_child_run import _merge_late_steer, _warn_child_budget
from tools.delegate_tool_registry import _active_subagents_lock, _handle_control_action


class Runtime(NativeRuntime):
    name = api_mode = "fake_native"
    session_attr = "native_session"

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        return self.session(agent).pending_work()


class TurnSession:
    """Codex-shaped: ``send`` is an RPC into the running turn, so nothing stays held on this side."""

    def __init__(self, accepts=True):
        self.accepts, self.taken, self.calls = accepts, [], []

    fate = Fate.DELIVERED

    def send(self, text, *, external=False):
        assert _active_subagents_lock.acquire(blocking=False), "a runtime's steer may block: never under the registry lock"
        _active_subagents_lock.release()
        if self.accepts:
            self.taken.append(text)
            self.calls.append((text, {"external": external}))
        return self.fate if self.accepts else Fate.MISSED


class InterruptSession(TurnSession):
    """A session whose ``send`` also takes ``interrupt`` (the controller's explicit redirect)."""

    def send(self, text, *, external=False, interrupt=False):
        fate = super().send(text, external=external)
        self.calls[-1][1]["interrupt"] = interrupt
        return fate


class QueueSession(TurnSession):
    """Claude-shaped: accepted text waits in the session for the turn's next boundary."""
    fate = Fate.QUEUED

    def undelivered_steers(self):
        return tuple(self.taken)


class Child(InterruptControlMixin):
    api_mode = "fake_native"
    _interrupt_requested = False
    _pending_steer = None
    _agent_runtime_ref = Runtime()

    def __init__(self, session=None):
        self.native_session = session
        self.session_id = "child"


PARENT = types.SimpleNamespace(session_id="parent")


@pytest.fixture(autouse=True)
def live_runtime(monkeypatch):
    monkeypatch.setitem(nr._REGISTRY, Runtime.name, Child._agent_runtime_ref)


@pytest.fixture
def registered():
    sids = []

    def register(child):
        sids.append(f"sa-native-{len(sids)}")
        _register_subagent({"subagent_id": sids[-1], "goal": "g", "status": "running", "agent": child,
                            "owner_agent_session_id": PARENT.session_id})
        return sids[-1]
    yield register
    for sid in sids:
        _unregister_subagent(sid)


def steer(sid):
    return json.loads(_handle_control_action("steer", sid, "use postgres", PARENT))


def listed():
    return json.loads(_handle_control_action("list", None, None, PARENT))["subagents"][0]


def test_a_steer_goes_to_the_child_runtime_not_the_buffer_only_hermes_own_loop_reads(registered):
    child = Child(TurnSession())
    assert steer_subagent(registered(child), "use postgres") is True
    assert child.native_session.taken == ["use postgres"]
    assert child._pending_steer is None


def test_a_steer_the_running_turn_took_is_reported_delivered(registered):
    sid = registered(Child(TurnSession()))
    assert steer(sid)["status"] == "delivered"
    assert listed()["steer_pending"] is False


def test_a_steer_the_session_still_holds_is_reported_queued_until_it_lands(registered):
    child = Child(QueueSession())
    answer = steer(registered(child))
    assert answer["status"] == "queued" and "missed_steer" in answer["note"]
    assert listed()["steer_pending"] is True
    child.native_session.taken.clear()  # the turn's next boundary took it
    assert listed()["steer_pending"] is False


@pytest.mark.parametrize("session", [TurnSession(accepts=False), None], ids=["no-live-turn", "no-session-yet"])
def test_a_steer_nothing_can_take_stays_queued_and_comes_back_as_missed(registered, session):
    child = Child(session)
    sid = registered(child)
    assert steer(sid)["status"] == "queued"
    assert listed()["steer_pending"] is True
    result = {}
    _merge_late_steer(result, sid, child)
    assert result["pending_steer"] == "use postgres"


def test_a_steer_after_steering_closed_is_refused_even_if_the_runtime_refuses_first(registered):
    child = Child(TurnSession(accepts=False))
    sid = registered(child)
    _merge_late_steer({}, sid, child)
    assert "error" in steer(sid)


def test_the_inactivity_warning_reaches_a_native_child_as_outside_text_never_the_controllers():
    child = Child(TurnSession())
    _warn_child_budget(child, 40, 50)
    [(text, kw)] = child.native_session.calls
    assert "delegation budget warning" in text and kw == {"external": True}
    assert child._pending_steer is None


def test_only_an_explicit_redirect_asks_a_native_session_to_cut_its_work():
    child = Child(InterruptSession())
    assert child.redirect("stop, use postgres") is True
    assert child.native_session.calls == [("stop, use postgres", {"external": False, "interrupt": True})]


def test_a_redirect_into_a_session_without_interrupt_is_still_its_send():
    """Codex-shaped ``send(text, *, external)``: the redirect is taken as before, never refused for the keyword."""
    child = Child(TurnSession())
    assert child.redirect("stop, use postgres") is True
    assert child.native_session.calls == [("stop, use postgres", {"external": False})]


def test_a_plain_steer_into_a_native_child_never_asks_for_a_cut(registered):
    child = Child(InterruptSession())
    steer(registered(child))
    assert child.native_session.calls == [("use postgres", {"external": False, "interrupt": False})]


def test_the_gateway_steer_of_a_native_parent_joins_its_turn_never_the_buffer_only_hermes_reads():
    from gateway.run_busy import GatewayBusySessionMixin

    parent = Child(InterruptSession())
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    runner = types.SimpleNamespace(_steer_active_subagents=GatewayBusySessionMixin._steer_active_subagents)
    assert GatewayBusySessionMixin._steer_running_agent(runner, parent, "use postgres") is True
    assert parent.native_session.calls == [("use postgres", {"external": False, "interrupt": False})]
    assert parent._pending_steer is None


def test_the_gateway_steer_fan_out_reaches_a_native_child():
    from gateway.run_busy import GatewayBusySessionMixin

    child = Child(TurnSession())
    parent = types.SimpleNamespace(_active_children=[child], _active_children_lock=threading.Lock())
    assert GatewayBusySessionMixin._steer_active_subagents(parent, "use postgres") == 1
    assert child.native_session.taken == ["use postgres"]


class WorkingSession:
    """Native background work that runs until the child's session closes or ends by itself, as Claude's and Codex's do."""

    def __init__(self, *work):
        self.work, self.on_closed, self.stopped = work, None, False

    def pending_work(self):
        return self.work

    def idle_seconds(self):
        return 0.0

    def release(self, on_closed):
        self.on_closed = on_closed

    def finish(self):
        self.work = ()
        self.on_closed()

    def close(self):
        self.stopped = bool(self.work)
        self.work = ()


def wait_for(predicate, what, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


def run_child(session, interrupted=False):
    parent = MagicMock(_delegate_depth=0, _session_db=None, model="test-model", interactive_mode=False)
    child = MagicMock(model="test-model", session_prompt_tokens=0, session_completion_tokens=0, api_mode="fake_native",
                      _agent_runtime_ref=Runtime(), native_session=session)
    child.close.side_effect = session.close
    child.run_conversation.return_value = {
        "final_response": "Two workers are running; their results will follow.", "completed": not interrupted,
        "interrupted": interrupted, "api_calls": 1, "messages": [],
    }
    with patch("run_agent.AIAgent", return_value=child):
        entry, = json.loads(delegate_task(goal="g", parent_agent=parent))["results"]
    return entry, child


def test_a_final_releases_the_child_its_native_work_runs_on_and_the_child_closes_with_it():
    session = WorkingSession("task-a", "task-b")
    entry, child = run_child(session)
    assert (entry["status"], entry["exit_reason"]) == ("completed", "completed")
    assert entry["summary"] == "Two workers are running; their results will follow."
    assert released_runtime_count() == 1 and not session.stopped
    child.close.assert_not_called()
    session.finish()
    wait_for(lambda: child.close.called, "the child to close with its work")
    assert released_runtime_count() == 0


def test_a_child_with_no_native_work_left_closes_as_before():
    session = WorkingSession()
    entry, child = run_child(session)
    assert (entry["status"], entry["exit_reason"]) == ("completed", "completed")
    child.close.assert_called()
    assert released_runtime_count() == 0


def test_a_stopped_child_is_not_released_the_stop_ends_its_work():
    session = WorkingSession("task-a")
    entry, child = run_child(session, interrupted=True)
    assert entry["status"] == "interrupted"
    child.close.assert_called()
    assert released_runtime_count() == 0
