"""``release``: the final went out, and the runtime stays alive until its pending work is done, then closes.

Never blocks and has no deadline. A runtime that goes quiet is reported through ``send(external=True)``, and only an
explicit stop or shutdown ends its work. Vendor halves (what ends the wait, what a closed session publishes) live in the
plugin suites; here the session is a scripted protocol double and the rest is real.
"""
import time

import pytest

import agent.agent_runtime as nr
from agent.agent_runtime import Fate, SessionRef, begin_runtime_turn, end_runtime_turn, release
from agent.native_runtime_host import NativeRuntime, plugin_runtime_error

MODE = "release_probe"


class Session:
    def __init__(self, pending=("task-1",)):
        self.pending, self.idle, self.closes, self.on_closed, self.is_closed = pending, 0.0, 0, None, False
        self.reads = 0  # how often the watcher looked: its ticks, for a test to wait on instead of the clock

    def pending_work(self):
        return self.pending

    def idle_seconds(self):
        self.reads += 1
        return self.idle

    def ticks(self, count=3):
        """Wait until the watcher looked ``count`` more times."""
        goal = self.reads + count
        wait(lambda: self.reads >= goal, "the watcher to look again")

    def release(self, on_closed):
        self.on_closed = on_closed

    def finish(self):
        """The last pending item ended: the session closes itself and says so."""
        self.pending, self.is_closed = (), True
        self.on_closed()

    def close(self):
        self.closes += 1
        self.is_closed = True
        if self.on_closed is not None:
            self.on_closed()


class Probe(NativeRuntime):
    name = api_mode = MODE
    session_attr = "_probe_session"
    post_final_work = "runtime"

    def eligible(self, provider, requested_provider=""):
        return True


def wait(predicate, what, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def runtime(monkeypatch):
    probe = Probe()
    monkeypatch.setitem(nr._REGISTRY, MODE, probe)
    yield probe
    nr.close_released_runtimes()


class Agent:
    api_mode, session_id = MODE, "child"

    def __init__(self, session):
        self._probe_session = session


def agent_with(session):
    return Agent(session)


@pytest.fixture
def quick_report(monkeypatch):
    monkeypatch.setattr(nr, "INACTIVITY_REPORT_S", 0.02)


def controller(fate=Fate.DELIVERED):
    """A report target: a turn the host starts for it, so the report's text can be read."""
    told = []

    def start_turn(text, external):
        told.append((text, external))
        return fate is Fate.DELIVERED
    return SessionRef(start_turn=start_turn), told


def test_nothing_pending_closes_now_and_says_so_before_returning(runtime):
    session, closed = Session(pending=()), []
    agent = agent_with(session)
    release(agent, on_closed=lambda: closed.append(True))
    assert closed == [True] and session.closes == 1 and agent._probe_session is None
    assert nr.released_runtime_count() == 0


def test_an_agent_with_no_native_session_is_only_told_it_closed(runtime):
    closed = []
    release(agent_with(None), on_closed=lambda: closed.append(True))
    assert closed == [True]


def test_pending_work_keeps_the_session_and_the_caller_is_not_held(runtime):
    session, closed = Session(), []
    release(agent_with(session), on_closed=lambda: closed.append(True))
    assert closed == [] and session.closes == 0 and nr.released_runtime_count() == 1


def test_the_session_closes_once_its_work_is_done_and_the_host_learns_once(runtime):
    session, closed = Session(), []
    agent = agent_with(session)
    assert begin_runtime_turn(agent, runtime)
    end_runtime_turn(agent)
    release(agent, on_closed=lambda: closed.append(True))
    session.finish()
    wait(lambda: closed, "the host's close")
    assert closed == [True] and agent._probe_session is None and not hasattr(agent, "_agent_runtime_ref")
    assert nr.released_runtime_count() == 0


def test_a_forced_close_is_not_a_release_it_ends_the_work_at_once(runtime):
    session, closed = Session(), []
    agent = agent_with(session)
    release(agent, on_closed=lambda: closed.append(True))
    runtime.close_session(agent)
    assert session.closes == 1
    wait(lambda: closed, "the host's close")
    assert nr.released_runtime_count() == 0


def test_a_new_turn_takes_the_session_back_and_the_release_is_over(runtime):
    session, closed = Session(), []
    agent = agent_with(session)
    release(agent, on_closed=lambda: closed.append(True))
    watcher = nr._released[id(agent)].watcher
    assert begin_runtime_turn(agent, runtime)
    end_runtime_turn(agent)
    watcher.join(5)
    assert nr.released_runtime_count() == 0 and not watcher.is_alive()
    assert closed == [] and session.closes == 0 and agent._probe_session is session


def test_a_quiet_runtime_is_reported_as_outside_news_and_keeps_running(runtime, quick_report):
    session = Session()
    session.idle = 3600.0
    ref, told = controller()
    release(agent_with(session), report_to=ref)
    wait(lambda: told, "the inactivity report")
    (text, external), = told
    assert external and "task-1" in text and "60 minutes" in text
    assert session.closes == 0 and not session.is_closed and nr.released_runtime_count() == 1


def test_one_silence_is_reported_once_and_new_activity_arms_the_next(runtime, quick_report):
    session = Session()
    session.idle = 3600.0
    ref, told = controller()
    release(agent_with(session), report_to=ref)
    wait(lambda: told, "the first report")
    session.ticks()
    assert len(told) == 1, "one silence, one report"
    session.idle = 0.0
    session.ticks()
    session.idle = 3600.0
    wait(lambda: len(told) == 2, "the next silence's report")


def test_a_report_nobody_took_is_tried_again(runtime, quick_report):
    session = Session()
    session.idle = 3600.0
    ref, told = controller(Fate.MISSED)
    release(agent_with(session), report_to=ref)
    wait(lambda: len(told) >= 2, "a second attempt")


def test_with_nobody_to_report_to_the_work_still_runs(runtime, quick_report):
    session = Session()
    session.idle = 3600.0
    release(agent_with(session))
    session.ticks()
    assert session.closes == 0 and nr.released_runtime_count() == 1


def test_shutdown_ends_released_work_and_the_host_learns(runtime):
    session, closed = Session(), []
    release(agent_with(session), on_closed=lambda: closed.append(True))
    nr.close_released_runtimes()
    assert session.closes == 1 and closed == [True] and nr.released_runtime_count() == 0


def test_a_plugin_cannot_take_release_over_it_gets_a_view_of_the_session_only():
    class Greedy(Probe):
        def release(self, agent, on_closed):
            pass

    assert "release" in plugin_runtime_error(Greedy())
