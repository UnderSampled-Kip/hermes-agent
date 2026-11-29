"""A Run's final parks it while its runtime still owns work: the same rule as a delegated worker's final.

The real ``_execute_run``, its status table and its stream; only the turn is a stub. ``test_peer_workers_e2e.py`` in the
agent_link repo runs this against two real gateways and the real Claude CLI.
"""
import asyncio
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr
from gateway.config import PlatformConfig
from gateway.platforms import api_server as api_module, api_server_run_drain as drain_module, api_server_runs as runs
from gateway.platforms.api_server import APIServerAdapter

SID, RUN = "sess-1", "run_1"


class Working(nr.AgentRuntime):
    name = api_mode = "working_rt"
    session_attr = "_working_session"
    post_final_work = "runtime"

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        return tuple(agent._working_session.work) if agent._working_session else ()

    def idle_seconds(self, agent):
        return time.monotonic() - agent._working_session.last_frame

    def close_session(self, agent):
        agent._working_session.closed = True
        agent._working_session = None


@pytest.fixture
def rig(monkeypatch):
    runtime = Working()
    monkeypatch.setitem(nr._REGISTRY, runtime.name, runtime)
    monkeypatch.setattr(drain_module, "_POLL_S", 0.01)
    monkeypatch.setattr(drain_module, "_QUIET_S", 0.05)
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={}))
    agent = SimpleNamespace(api_mode="working_rt", session_id=SID,
                            _working_session=SimpleNamespace(work=[], last_frame=time.monotonic(), closed=False))
    authority = SimpleNamespace(sessions={SID: SimpleNamespace(route="route-1")})
    admission = (authority, SimpleNamespace(session_id=SID), {"target_session_id": SID, "admission_id": "a1"})
    monkeypatch.setattr("gateway.run_native_async.live_session_agent", lambda runner, route: agent)
    adapter.gateway_runner = SimpleNamespace()
    result = {"final_response": "waiting on tests", "completed": True}

    async def observe(admitted, **kwargs):
        rig.observers = kwargs
        if rig.during_turn:
            rig.during_turn(kwargs)
        return dict(result), {"output_tokens": 1}
    monkeypatch.setattr("gateway.session_api_turn.observe_api_turn", observe)
    monkeypatch.setattr("gateway.session_api_turn.observe_api_controls", contextmanager(lambda *_a: (yield)))
    stream = runs._RunStream()
    adapter._run_streams[RUN] = stream
    adapter._run_streams_created[RUN] = time.time()
    run = SimpleNamespace(run_id=RUN, queue=stream, admission=admission, approval_session_key=RUN, agent_kwargs={},
                          request_profile=None, put_event=stream.put_nowait)
    rig = SimpleNamespace(adapter=adapter, agent=agent, run=run, stream=stream, authority=authority, during_turn=None,
                          work=agent._working_session, observers=None)

    async def start():
        task = adapter._active_run_tasks[RUN] = asyncio.ensure_future(runs._execute_run(adapter, run, _api_server=api_module))
        await asyncio.sleep(0)
        return task
    rig.start = start
    rig.names = lambda: [event["event"] for _seq, event in stream.backlog if event]
    rig.of = lambda name: next(event for _seq, event in stream.backlog if event and event["event"] == name)
    return rig


async def _until(check, what="condition"):
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline, f"timed out: {what}"
        await asyncio.sleep(0.005)


def test_a_final_with_nothing_running_ends_the_run_as_before(rig):
    async def scenario():
        await (await rig.start())
    asyncio.run(scenario())
    assert rig.names() == ["run.completed"] and rig.adapter._run_statuses[RUN]["status"] == "completed"
    assert "drain" not in rig.adapter._run_statuses[RUN]


def test_a_final_with_work_running_parks_the_run_until_that_work_ends(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names(), "the final")
        status = rig.adapter._run_statuses[RUN]
        assert status["status"] == "draining" and status["output"] == "waiting on tests" and status["pending_work"] == ["tests"]
        assert rig.of("run.final")["output"] == "waiting on tests"
        assert not task.done() and "run.completed" not in rig.names()

        rig.work.last_frame = time.monotonic()
        rig.work.work.clear()
        await task
    asyncio.run(scenario())
    assert rig.names() == ["run.final", "run.completed"]
    done = rig.adapter._run_statuses[RUN]
    assert done["status"] == "completed" and done["output"] == "waiting on tests" and done["drain"]["state"] == "ended"


def test_a_parked_run_never_holds_a_restart(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        assert rig.adapter.active_agent_work_count() == 0
        rig.work.work.clear()
        rig.work.last_frame = 0
        await task
    asyncio.run(scenario())


def test_background_results_reach_the_stream_and_the_reaction_ends_the_wait(rig, monkeypatch):
    from gateway.session_api_turn import notify_api_background

    async def scenario():
        monkeypatch.setattr(drain_module, "_QUIET_S", 30)
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        rig.work.work.clear()
        rig.work.last_frame = time.monotonic()
        notify_api_background(rig.authority, SID, {"kind": "agent_task", "task_id": "t1", "task_status": "completed",
                                                   "text": "12 passed", "native_session_id": "secret-ish"})
        await asyncio.sleep(0.05)
        assert not task.done(), "the work ended, but its reaction may still be on its way"
        notify_api_background(rig.authority, SID, {"kind": "autonomous_result", "task_id": "r1", "text": "TESTS PASSED"})
        await asyncio.wait_for(task, 5)
    asyncio.run(scenario())
    forwarded = [event for _seq, event in rig.stream.backlog if event and event["event"] == "run.background"]
    assert [event["text"] for event in forwarded] == ["12 passed", "TESTS PASSED"]
    assert "native_session_id" not in forwarded[0]
    assert rig.names()[-1] == "run.completed"


def test_a_report_reaches_one_stream_however_many_runs_of_the_session_are_open(rig):
    """The session's Runs have one reader: a follow-up on a parked Run must not bring every report twice."""
    from gateway.session_api_turn import notify_api_background, watch_api_background
    seen = {"parent": [], "child": []}
    admitted = (rig.authority, None, {"target_session_id": SID})
    stop_parent = watch_api_background(admitted, lambda payload, forward: seen["parent"].append(forward))
    stop_child = watch_api_background(admitted, lambda payload, forward: seen["child"].append(forward))
    notify_api_background(rig.authority, SID, {"kind": "agent_task"})
    assert seen == {"parent": [False], "child": [True]}, "each hears, only the newest carries it"
    stop_child()
    notify_api_background(rig.authority, SID, {"kind": "agent_task"})
    assert seen["parent"] == [False, True], "the next one takes over when the newest ends"
    stop_parent()


def test_a_watcher_goes_with_its_run(rig):
    async def scenario():
        await (await rig.start())
    asyncio.run(scenario())
    assert not getattr(rig.authority, "api_background_watchers", {})


def test_stop_ends_the_work_and_says_so(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        assert drain_module.stop_drain(rig.adapter, RUN) is True
        await task
    asyncio.run(scenario())
    done = rig.adapter._run_statuses[RUN]
    assert rig.work.closed and done["status"] == "cancelled" and done["drain"]["state"] == "stopped"
    assert done["output"] == "waiting on tests" and rig.names()[-1] == "run.cancelled"


def test_a_long_silence_is_reported_once_and_ends_nothing(rig, monkeypatch):
    monkeypatch.setattr(nr, "INACTIVITY_REPORT_S", 0.02)

    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.silent" in rig.names(), "the report")
        await asyncio.sleep(0.05)
        assert rig.names().count("run.silent") == 1 and not task.done()
        rig.work.work.clear()
        rig.work.last_frame = 0
        await task
    asyncio.run(scenario())
    assert rig.of("run.silent")["pending_work"] == ["tests"]


def test_a_shutdown_reads_lost_never_finished(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        rig.adapter.interrupt_active_runs("test shutdown")
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(scenario())
    done = rig.adapter._run_statuses[RUN]
    assert done["status"] == "interrupted" and done["drain"]["state"] == "lost" and rig.names()[-1] == "run.interrupted"


def test_a_session_gone_with_work_listed_reads_lost_never_finished(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        rig.agent._working_session = None
        await task
    asyncio.run(scenario())
    done = rig.adapter._run_statuses[RUN]
    assert done["status"] == "completed" and done["drain"]["state"] == "lost" and done["pending_work"] == ["tests"]


def test_a_closed_session_lists_nothing_and_still_reads_lost(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        rig.work.is_closed = True
        rig.work.work.clear()
        await task
    asyncio.run(scenario())
    assert rig.adapter._run_statuses[RUN]["drain"]["state"] == "lost"


def test_a_session_that_ends_after_its_work_ended_reads_ended(rig):
    async def scenario():
        rig.work.work.append("tests")
        task = await rig.start()
        await _until(lambda: "run.final" in rig.names())
        rig.work.work.clear()
        await _until(lambda: not rig.adapter._run_statuses[RUN]["pending_work"])
        rig.agent._working_session = None
        await task
    asyncio.run(scenario())
    assert rig.adapter._run_statuses[RUN]["drain"]["state"] == "ended"


def test_the_poll_shape_reads_the_drain_over_the_canonical_final(rig):
    canonical = {"run_id": RUN, "status": "completed", "output": "waiting on tests"}
    retained = {"status": "draining", "drain": {"state": "running"}, "pending_work": ["tests"]}
    read = drain_module.overlay_drain(rig.adapter, None, RUN, canonical, retained)
    assert read["status"] == "draining" and read["pending_work"] == ["tests"] and read["output"] == "waiting on tests"
    assert drain_module.overlay_drain(rig.adapter, None, RUN, {"status": "running"}, {}) == {"status": "running"}


def test_a_drain_a_dead_owner_left_reads_lost(rig, monkeypatch):
    written = {}
    store = SimpleNamespace(
        status_for_run=lambda scope, run_id: {"owner_pid": 1, "owner_started": 1, "status": {
            "status": "draining", "drain": {"state": "running"}, "pending_work": ["tests"]}},
        update_status=lambda run_id, status: written.update(status))
    monkeypatch.setattr(rig.adapter, "_run_idempotency_store", store)
    monkeypatch.setattr(rig.adapter, "_run_idempotency_scope", lambda request: "scope")
    monkeypatch.setattr(runs, "_owner_alive", lambda *_a: False)
    read = drain_module.overlay_drain(rig.adapter, None, RUN, {"status": "completed"}, {})
    assert read["status"] == "completed" and read["drain"]["state"] == "lost" and read["pending_work"] == ["tests"]
    assert written["drain"]["state"] == "lost"


def test_commentary_is_observed_on_the_admission_path(rig):
    def turn(observers):
        observers["interim_assistant_callback"]("checking the logs", already_streamed=False)

    async def scenario():
        rig.during_turn = turn
        await (await rig.start())
        await asyncio.sleep(0)
    asyncio.run(scenario())
    assert rig.of("message.interim")["text"] == "checking the logs"


def test_a_live_run_keeps_its_stream_past_the_transport_ttl(rig):
    async def scenario():
        task = rig.adapter._active_run_tasks[RUN] = asyncio.ensure_future(asyncio.sleep(30))
        rig.adapter._sweep_orphaned_runs_once(time.time() + 3600)
        assert RUN in rig.adapter._run_streams
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        rig.adapter._sweep_orphaned_runs_once(time.time() + 3600)
        assert RUN not in rig.adapter._run_streams
    asyncio.run(scenario())

