"""The gateway honours a runtime's pending post-final work: idle-TTL and LRU-cap eviction (which retire the owner and so
end that work) defer for an agent whose runtime still owns pending work, like a mid-turn agent, but only for a bounded
grace so a work item that never terminates cannot pin a cached agent forever."""
import threading
import time
import types
from collections import OrderedDict
from unittest.mock import MagicMock

import pytest

from agent import agent_runtime as nr


class Owning(nr.AgentRuntime):
    name = api_mode = "evict_rt"
    session_attr = "_evict_session"
    post_final_work = "runtime"

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        return ("job-1",) if getattr(agent, "_pending", False) else ()


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    rt = Owning()
    monkeypatch.setitem(nr._REGISTRY, rt.name, rt)


def _runner():
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._agent_cache = OrderedDict()
    runner._agent_cache_lock = threading.Lock()
    runner._running_agents = {}
    runner._cleanup_agent_resources = MagicMock()
    runner._spawn_release_thread = MagicMock()
    return runner


def _agent(idle, pending):
    return types.SimpleNamespace(_last_activity_ts=time.time() - idle, _evict_session=object(), _pending=pending)


def test_idle_sweep_defers_for_pending_work_within_the_grace_then_retires(monkeypatch):
    from gateway import run as gw_run
    monkeypatch.setattr(gw_run, "_AGENT_CACHE_IDLE_TTL_SECS", 1000.0)
    runner = _runner()
    runner._agent_cache["working"] = (_agent(idle=1500, pending=True), "sig")
    runner._agent_cache["quiet"] = (_agent(idle=1500, pending=False), "sig")
    runner._agent_cache["stuck"] = (_agent(idle=9000, pending=True), "sig")
    assert runner._sweep_idle_cached_agents() == 2
    assert set(runner._agent_cache) == {"working"}, "quiet retires; stuck work is past its grace; working is deferred"


def test_lru_cap_keeps_an_over_cap_cache_rather_than_retire_pending_work(monkeypatch):
    from gateway import run as gw_run
    monkeypatch.setattr(gw_run, "_AGENT_CACHE_MAX_SIZE", 1)
    runner = _runner()
    runner._agent_cache["working"] = (_agent(idle=10, pending=True), "sig")
    runner._agent_cache["newer"] = (_agent(idle=1, pending=False), "sig")
    with runner._agent_cache_lock:
        runner._enforce_agent_cache_cap()
    assert set(runner._agent_cache) == {"working", "newer"}
    assert runner._spawn_release_thread.call_count == 0
