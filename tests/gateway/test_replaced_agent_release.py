"""An agent leaves the agent cache with its runtime owner, or the owner has no one left to close it.

A native runtime's session outlives foreground turns on a thread that keeps the agent alive, so a cached agent dropped
without a release never goes away: a Claude owner keeps its CLI on the native session, the guard against a second writer
refuses every later resume, and a session reset cannot help, because reset evicts what the cache holds and the old agent
is no longer there. These tests run the real lookup, signature and eviction paths with a runtime that records each step.
"""
import threading
import types
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest

from agent import agent_runtime as nr
from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_execution import GatewaySessionAgentMixin

KEY = "agent:main:matrix:dm:!room"
RUNTIME = {"provider": "anthropic", "api_mode": "owning_rt"}


class Owning(nr.AgentRuntime):
    name = api_mode = "owning_rt"
    session_attr = "_owning_session"
    post_final_work = "runtime"

    def __init__(self):
        self.log = []

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        return tuple(agent._owning_session.work)

    def close_session(self, agent):
        self.log.append(("close", agent.name))
        agent._owning_session = None


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    rt = Owning()
    monkeypatch.setitem(nr._REGISTRY, rt.name, rt)
    return rt


class Turn(GatewaySessionAgentMixin):
    """One turn's agent resolution: everything but the construction of the fresh agent is the gateway's."""

    def __init__(self, runner, runtime, toolsets, session_id="s1"):
        self._runner, self._runtime = runner, runtime
        self._ctx = types.SimpleNamespace(session_key=KEY, session_id=session_id, enabled_toolsets=toolsets, user_config={},
                                          interim_assistant_messages_enabled=True,
                                          source=SessionSource(platform=Platform.MATRIX, chat_id="c", user_id="u"), _interrupt_depth=0)

    def _skip_context_files(self, platform_key):
        return False

    def _current_message_count(self):
        return self._runner.message_count

    def _build_fresh_agent(self, *args):
        self._runtime.log.append(("build", "fresh"))
        return agent("fresh")

    def resolve(self):
        return self._resolve_turn_agent({"model": "m", "runtime": RUNTIME}, "matrix", "", 10, None, {})


def agent(name, *, work=()):
    return types.SimpleNamespace(name=name, _owning_session=types.SimpleNamespace(work=list(work)), release_clients=MagicMock())


def runner_with(cached, toolsets=("a",), message_count=3):
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._agent_cache = OrderedDict()
    runner._agent_cache_lock = threading.Lock()
    runner._running_agents = {}
    runner._session_states = {}
    runner._session_db = None
    runner.session_store = None
    runner.message_count = message_count
    runner._spawn_release_thread = MagicMock()
    runner._enforce_agent_cache_cap = MagicMock()
    runner._apply_fallback_chain_to_agent = MagicMock()
    runner._refresh_fallback_model = MagicMock(return_value=None)
    sig = runner._agent_config_signature("m", RUNTIME, list(toolsets), "", cache_keys=runner._extract_cache_busting_config({}),
                                         user_id="u", user_id_alt=None, skip_context_files=False)
    runner._agent_cache[KEY] = (cached, sig, message_count, "s1")
    return runner


def test_the_incidents_edit_changes_the_signature_though_the_plugin_never_loaded():
    """`hermes tools enable plugin_agent_link --platform matrix`: an unknown toolset passes through as an explicit entry."""
    from hermes_cli.tools_config import _get_platform_tools
    before = {"platform_toolsets": {"matrix": ["hermes-cli"]}}
    after = {"platform_toolsets": {"matrix": ["hermes-cli", "plugin_never_loaded"]}}
    assert "plugin_never_loaded" in _get_platform_tools(after, "matrix") - _get_platform_tools(before, "matrix")


def test_a_changed_signature_closes_the_old_owner_before_the_fresh_agent_exists(runtime):
    old = agent("old")
    runner = runner_with(old, toolsets=("a",))
    fresh, reused = Turn(runner, runtime, ["a", "plugin_agent_link"]).resolve()
    assert not reused and fresh.name == "fresh" and runner._agent_cache[KEY][0] is fresh
    assert runtime.log == [("close", "old"), ("build", "fresh")], "the fresh agent resumes the session the old one held"
    assert runner._spawn_release_thread.call_args.args[1] == (old,), "and the rest of the old agent is released"


def test_an_unchanged_signature_keeps_the_agent_and_its_owner(runtime):
    old = agent("old")
    runner = runner_with(old, toolsets=("a",))
    same, reused = Turn(runner, runtime, ["a"]).resolve()
    assert reused and same is old and runtime.log == []
    runner._spawn_release_thread.assert_not_called()


def test_a_cross_process_write_closes_the_old_owner_before_the_fresh_agent_exists(runtime):
    old = agent("old")
    runner = runner_with(old, toolsets=("a",), message_count=3)
    runner.message_count = 4
    Turn(runner, runtime, ["a"]).resolve()
    assert runtime.log == [("close", "old"), ("build", "fresh")]


def test_work_the_old_owner_still_runs_is_not_ended_by_a_config_change(runtime):
    """Nothing reports the edit to the running worker, and tools a config write adds can wait for it to end."""
    old = agent("old", work=["task-1"])
    runner = runner_with(old, toolsets=("a",))
    kept, reused = Turn(runner, runtime, ["a", "b"]).resolve()
    assert reused and kept is old and runtime.log == []

    old._owning_session.work.clear()
    fresh, reused = Turn(runner, runtime, ["a", "b"]).resolve()
    assert not reused and fresh.name == "fresh" and runtime.log == [("close", "old"), ("build", "fresh")]


def test_an_agent_still_in_its_slot_is_released_when_the_slot_clears_not_under_the_turn(runtime):
    old = agent("old")
    runner = runner_with(old, toolsets=("a",))
    runner._running_agents[KEY] = old
    Turn(runner, runtime, ["a", "b"]).resolve()
    assert runtime.log == [("build", "fresh")], "never under a turn"
    runner._spawn_release_thread.assert_not_called()

    runner._running_agents.pop(KEY)
    assert runner._peek_session_state(KEY).turn.retired_agents == [old]


def test_an_ordinary_agent_is_released_without_a_runtime_in_the_way(runtime):
    old = types.SimpleNamespace(name="old", release_clients=MagicMock())
    runner = runner_with(old, toolsets=("a",))
    Turn(runner, runtime, ["a", "b"]).resolve()
    assert runtime.log == [("build", "fresh")]
    assert runner._spawn_release_thread.call_args.args[1] == (old,)


def test_a_runtime_owner_evicted_mid_turn_is_released_when_the_turn_ends(runtime):
    """Whatever evicts it (a fallback's drift check, /yolo, a model switch), the cache was its only way back."""
    running = agent("running")
    runner = runner_with(running)
    runner._running_agents[KEY] = running
    runner._session_state(KEY)
    runner._evict_cached_agent(KEY)
    assert runtime.log == [] and KEY not in runner._agent_cache

    runner._release_running_agent_state(KEY)
    assert runner._spawn_release_thread.call_args.args[1] == (running,)


def test_an_ordinary_agent_evicted_mid_turn_stays_the_collectors_as_before(runtime):
    running = types.SimpleNamespace(name="running", release_clients=MagicMock())
    runner = runner_with(running)
    runner._running_agents[KEY] = running
    state = runner._session_state(KEY)
    runner._evict_cached_agent(KEY)
    assert state.turn.retired_agents == []
