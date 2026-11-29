"""Delegated children on a native runtime (Claude Code, Codex): the runtime owns the turn, so steering a child and
ending its work go through the runtime's session, never Hermes' own loop."""
import json
import threading
import types

import pytest

import agent.agent_runtime as nr
from agent.agent_runtime import Fate
from agent.native_runtime_host import NativeRuntime
from agent.interrupt_control import InterruptControlMixin
from tools.delegate_tool import _register_subagent, _unregister_subagent, steer_subagent
from tools.delegate_tool_child_run import _merge_late_steer, _warn_child_budget
from tools.delegate_tool_registry import _active_subagents_lock, _handle_control_action


class Runtime(NativeRuntime):
    name = api_mode = "fake_native"
    session_attr = "native_session"

    def eligible(self, provider, requested_provider=""):
        return True


class TurnSession:
    """Codex-shaped: ``send`` is an RPC into the running turn, so nothing stays held on this side."""

    def __init__(self, accepts=True):
        self.accepts, self.taken = accepts, []

    fate = Fate.DELIVERED

    def send(self, text, *, external=False):
        assert _active_subagents_lock.acquire(blocking=False), "a runtime's steer may block: never under the registry lock"
        _active_subagents_lock.release()
        if self.accepts:
            self.taken.append(text)
        return self.fate if self.accepts else Fate.MISSED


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


def test_the_inactivity_warning_reaches_a_native_child_instead_of_coming_back_as_a_missed_steer():
    child = Child(TurnSession())
    _warn_child_budget(child, 40, 50)
    assert "delegation budget warning" in child.native_session.taken[0]
    assert child._pending_steer is None


def test_the_gateway_steer_fan_out_reaches_a_native_child():
    from gateway.run_busy import GatewayBusySessionMixin

    child = Child(TurnSession())
    parent = types.SimpleNamespace(_active_children=[child], _active_children_lock=threading.Lock())
    assert GatewayBusySessionMixin._steer_active_subagents(parent, "use postgres") == 1
    assert child.native_session.taken == ["use postgres"]
