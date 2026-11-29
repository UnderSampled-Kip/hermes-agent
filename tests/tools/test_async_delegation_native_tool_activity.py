"""A native runtime's quiet tool keeps a delegated child busy for the async stale monitor, for exactly as long as the
tool runs in that turn.

Real pieces: ``AIAgent.run_conversation``'s external-runtime dispatch (one ``RuntimeProgress`` per turn, ended at
settlement), ``AIAgent.get_activity_summary``, the batch progress sampler and the stale-monitor sweep. The runtime is a
minimal registered ``AgentRuntime`` publishing native tool events the way the Claude/Codex adapters do (their own event
mapping is covered by each plugin's tests); no display callback is attached, and the monitor clock is data."""
import pytest

from agent import agent_runtime as nr
from agent.runtime_turn_result import turn_result
from tools import async_delegation as watchdog
from tools.delegate_tool_dispatch import _batch_progress_token


class NativeTools(nr.AgentRuntime):
    name = api_mode = "native_tools_rt"
    session_attr = "_native_tools_session"
    progress = "turn"

    def __init__(self, during=None):
        self.during, self.handles = during, []

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, progress, **turn):
        self.handles.append(progress)
        if self.during is not None:
            self.during(agent, progress)
        messages.append({"role": "assistant", "content": "final"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="final",
                           agent_persisted=True)


@pytest.fixture
def agent(monkeypatch):
    from run_agent import AIAgent
    rt = NativeTools()
    monkeypatch.setitem(nr._REGISTRY, rt.name, rt)
    monkeypatch.setattr(watchdog, "_records", {})
    child = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=rt.api_mode,
                    model="m1", quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    child._spawn_background_review = lambda **kw: None
    child._test_native_rt = rt
    yield child
    child.close()


def _monitor(child, at: float) -> dict:
    """Register ``child`` with the stale monitor as a started async delegation last seen progressing at ``at``."""
    token, _ = _batch_progress_token([child])
    record = {"delegation_id": f"d{len(watchdog._records)}", "status": "running", "_started": True,
              "_progress_token": token, "_progress_ts": at, "progress_fn": lambda: _batch_progress_token([child])}
    watchdog._records[record["delegation_id"]] = record
    return record


def _sweep(at: float):
    with watchdog._records_lock:
        return watchdog._sweep_stale_locked(at)


def _current(child):
    return child.get_activity_summary()["current_tool"]


def test_a_quiet_native_tool_outlives_the_idle_ceiling_still_stalls_at_the_busy_one_and_clears_on_completion(agent):
    seen = {}

    def during(child, progress):
        progress.tool_started("native-bash-1", "Bash", {"command": "sleep 540"})
        seen["in_tool"] = _batch_progress_token([child])[1]
        record = _monitor(child, 100.0)
        seen["idle_sweep"] = _sweep(100.0 + watchdog._STALE_IDLE_SECONDS + 1)[0]
        seen["status_after_idle"] = record["status"]
        seen["busy_sweep"] = _sweep(100.0 + watchdog._STALE_IN_TOOL_SECONDS)[0]
        seen["threshold"] = record.get("_stall_threshold_seconds")
        progress.tool_completed("native-bash-1", "Bash", {"command": "sleep 540"}, result="done")
        seen["after_completion"] = (_current(child), _batch_progress_token([child])[1])
        record = _monitor(child, 100.0)
        seen["idle_after_completion"] = _sweep(100.0 + watchdog._STALE_IDLE_SECONDS + 1)[0]
        seen["idle_threshold"] = record.get("_stall_threshold_seconds")

    agent._test_native_rt.during = during
    assert agent.run_conversation("go")["final_response"] == "final"
    assert seen["in_tool"] is True, "the running native tool is host-visible busy state, with no display sink attached"
    assert seen["idle_sweep"] == [] and seen["status_after_idle"] == "running"
    assert [in_tool for _, _, in_tool in seen["busy_sweep"]] == [True]
    assert seen["threshold"] == watchdog._STALE_IN_TOOL_SECONDS, "a truly stuck native tool is still interrupted"
    assert seen["after_completion"] == (None, False)
    assert len(seen["idle_after_completion"]) == 1 and seen["idle_threshold"] == watchdog._STALE_IDLE_SECONDS
    assert _current(agent) is None


def test_overlapping_native_calls_keep_their_own_identity_and_host_tool_state_is_left_alone(agent):
    seen = []

    def during(child, progress):
        progress.tool_started("a1", "Bash")
        progress.tool_started("b1", "Read")
        progress.tool_started("a1", "Bash")              # a re-reported start of the same call
        seen.append(_current(child))
        progress.tool_completed("zz", "unknown")        # a result for a call this turn never started
        seen.append(_current(child))
        progress.tool_completed("a1", "Bash")
        progress.tool_completed("a1", "Bash")           # duplicate completion
        seen.append(_current(child))
        child._current_tool = "terminal"                 # the host's own executor runs a Hermes tool meanwhile
        seen.append(_current(child))
        child._current_tool = None
        seen.append(_current(child))
        # b1 never completes: the turn settles with it still open (interrupted native work).

    agent._test_native_rt.during = during
    agent.run_conversation("go")
    assert seen == ["Bash, Read", "Bash, Read", "Read", "terminal", "Read"]
    assert _current(agent) is None and _batch_progress_token([agent])[1] is False
