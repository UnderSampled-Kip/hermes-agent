"""A native runtime's work that outlives the foreground turn (``post_final_work == "runtime"``) is held by the CACHED
agent between turns, not by a running turn or a released session. ``/update`` restarts when idle, a suspend freezes the
process and a stop drains: each must see that work, or the restart retires the cached agent and ends it mid-run."""
import threading
from types import SimpleNamespace

import pytest

from agent import agent_runtime
from agent.native_runtime_host import NativeRuntime
from tests.gateway.restart_test_helpers import make_restart_runner


class _Owning(NativeRuntime):
    name = api_mode = "example_native"
    display_name = "Example"
    session_attr = "_example_session"
    post_final_work = "runtime"

    def __init__(self):
        self.pending = ("child-1",)

    def eligible(self, provider, requested_provider=""):
        return False

    def pending_work(self, agent):
        return self.pending if self.session(agent) is not None else ()


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    registered = _Owning()
    agent_runtime.register_runtime(registered)
    return registered


def _runner_with_cached(runtime):
    runner, _adapter = make_restart_runner()
    agent = SimpleNamespace(api_mode="example_native", _example_session=object(), _agent_runtime_ref=runtime,
                            session_id="sess-1")
    runner._agent_cache = {"agent:main:matrix:dm:room": (agent, "sig")}
    runner._agent_cache_lock = threading.Lock()
    return runner, agent


def test_cached_native_work_holds_restart_sleep_and_drain_and_is_named(runtime):
    from gateway.restart_when_idle import _idle
    runner, _agent = _runner_with_cached(runtime)

    assert _idle(runner) is False
    assert runner._scale_to_zero_has_live_background_work() is True
    assert runner._drain_work_counts()[3] == 1
    units = [u for u in runner._describe_active_work() if u.get("kind") == "native"]
    assert units == [{"kind": "native", "session": "agent:main:matrix:dm:room", "runtime": "example_native",
                      "pending": 1, "pid": units[0]["pid"]}]

    runtime.pending = ()
    assert _idle(runner) is True
    assert runner._drain_work_counts()[3] == 0
    assert not [u for u in runner._describe_active_work() if u.get("kind") == "native"]


def test_a_running_turn_is_counted_once(runtime):
    runner, agent = _runner_with_cached(runtime)
    runner._running_agents = {"agent:main:matrix:dm:room": agent}
    assert not [u for u in runner._describe_active_work() if u.get("kind") == "native"]
    assert runner._drain_work_counts()[3] == 0


def test_released_native_work_holds_restart_until_reported_silent(runtime, monkeypatch):
    from gateway.restart_when_idle import _idle
    runner, _adapter = make_restart_runner()
    work = [{"session": "child", "runtime": "example_native", "pending": 1, "idle_s": 5.0}]
    monkeypatch.setattr(agent_runtime, "released_runtime_work", lambda: work)
    assert _idle(runner) is False
    assert [u for u in runner._describe_active_work() if u.get("kind") == "native"][0]["released"] is True
    work[0]["idle_s"] = agent_runtime.INACTIVITY_REPORT_S + 1
    assert _idle(runner) is True
