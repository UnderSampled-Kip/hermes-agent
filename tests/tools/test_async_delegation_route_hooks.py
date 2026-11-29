"""A background delegate_task unit exposes its lifetime to plugins and honours a plugin-bound approval route.

Real here: agent.subagents.background dispatch/worker/finalize, the approval queue and waiter, resolve_approval_callback.
Faked: only the hook sink (a recorder standing in for plugin callbacks) and the unit's runner.
"""
import threading

import pytest

from agent.transports import native_approval as cpa
from approval import context as approval_context, gate as approval
from tests.waiting import wait_until
from agent.subagents import background as ad

KEY = "agent:main:matrix:group:!room:example.org"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    approval._gateway_queues.clear()
    approval._gateway_notify_cbs.clear()
    ad._reset_for_tests()
    monkeypatch.setattr(approval_context, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: True)
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 30)
    token = approval_context.set_current_session_key(KEY)
    yield
    approval_context.reset_current_session_key(token)
    wait_until(lambda: not ad.active_count(), what="the delegations to end")
    ad._reset_for_tests()
    approval._gateway_queues.clear()
    approval._gateway_notify_cbs.clear()


def _dispatch(runner):
    handle = ad.dispatch_async_delegation(
        goal="fetch", context=None, toolsets=None, role="leaf", model="m", session_key=KEY,
        parent_session_id="sess-origin", runner=runner, max_async_children=3)
    assert handle["status"] == "dispatched"
    return handle["delegation_id"]


@pytest.fixture
def hooks(monkeypatch):
    calls = []
    import hermes_cli.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **kw: calls.append((name, threading.get_ident(), kw)) or [])
    return calls


def test_start_runs_on_the_workers_thread_before_the_runner_and_end_once_after_it(hooks):
    seen = {}

    def runner():
        seen["worker"] = threading.get_ident()
        seen["hooks_before_runner"] = [c[0] for c in hooks]
        return {"status": "completed", "summary": "ok"}
    delegation_id = _dispatch(runner)
    wait_until(lambda: [c[0] for c in hooks].count("background_delegation_end") == 1)
    names = [c[0] for c in hooks]
    assert names == ["background_delegation_start", "background_delegation_end"]
    assert seen["hooks_before_runner"] == ["background_delegation_start"]
    assert hooks[0][1] == seen["worker"]  # same thread: a bind made there is the runner's context
    for _, _, kw in hooks:
        assert kw["delegation_id"] == delegation_id and kw["session_key"] == KEY and kw["parent_session_id"] == "sess-origin"
        assert kw["goal"] == "fetch" and kw["role"] == "leaf"


def test_a_bind_made_in_the_start_hook_is_the_route_the_runners_ask_queues_on(monkeypatch):
    import hermes_cli.lifecycle as lifecycle
    from tools.terminal_tool import _get_approval_callback  # noqa: F401  (import side effects match a child)
    route, delivered = KEY + "#route", []
    answered = threading.Event()

    def start_hook(name, **kw):
        if name == "background_delegation_start":
            approval.register_gateway_notify(route, lambda data: (delivered.append(data),
                                                                  approval.resolve_gateway_approval(route, "once", request_id=data["request_id"])))
            approval_context.bind_approval_route(route)
        return []
    monkeypatch.setattr(lifecycle, "invoke_hook", start_hook)
    out = []

    def runner():
        callback = cpa.resolve_approval_callback()
        out.append((callback, callback("run escalated", "needs network", allow_permanent=False)))
        answered.set()
        return {"status": "completed", "summary": "ok"}
    # no notifier on the session key at all: only the bound route can answer
    _dispatch(runner)
    assert answered.wait(5)
    assert out[0][0] is cpa.gateway_approval_prompt and out[0][1] == "once"
    assert len(delivered) == 1 and delivered[0]["allow_session"] is False


def test_without_a_bound_route_the_same_child_has_no_surface_and_fails_closed(hooks):
    out = []

    def runner():
        out.append(cpa.resolve_approval_callback())
        return {"status": "completed", "summary": "ok"}
    _dispatch(runner)
    wait_until(lambda: out)
    assert out == [None]


def test_forced_finalization_ends_the_unit_once_while_the_worker_is_still_running(hooks):
    release = threading.Event()
    started = threading.Event()
    worker = []

    def runner():
        worker.append(threading.current_thread())
        started.set()
        release.wait(10)
        return {"status": "completed", "summary": "late"}
    delegation_id = _dispatch(runner)
    assert started.wait(5)
    ad._finalize(delegation_id, {"status": "error", "error": "stalled"}, "error")
    assert [c[0] for c in hooks].count("background_delegation_end") == 1
    release.set()
    worker[0].join(5)
    assert [c[0] for c in hooks].count("background_delegation_end") == 1  # the late return is a no-op


def test_a_failing_hook_never_breaks_the_unit(monkeypatch):
    import hermes_cli.lifecycle as lifecycle

    def boom(name, **kw):
        raise RuntimeError("plugin bug")
    monkeypatch.setattr(lifecycle, "invoke_hook", boom)
    ran = threading.Event()
    _dispatch(lambda: (ran.set(), {"status": "completed", "summary": "ok"})[1])
    assert ran.wait(5)


def test_a_route_wait_counts_as_human_wait_of_the_session_whose_tool_batch_it_blocks(monkeypatch):
    """The route queues under its own key; the concurrent tool batch excludes ``human_wait_seconds(<session key>)``."""
    from approval.human_wait import human_wait_seconds
    import hermes_cli.lifecycle as lifecycle
    route, queued = KEY + "#route", threading.Event()

    def start_hook(name, **kw):
        if name == "background_delegation_start":
            approval.register_gateway_notify(route, lambda data: queued.set())
            approval_context.bind_approval_route(route)
        return []
    monkeypatch.setattr(lifecycle, "invoke_hook", start_hook)
    before = human_wait_seconds(KEY)
    _dispatch(lambda: (cpa.resolve_approval_callback()("run escalated", "x", allow_permanent=False),
                       {"status": "completed", "summary": "ok"})[1])
    assert queued.wait(5)
    wait_until(lambda: human_wait_seconds(KEY) - before >= 1.0, what="the parked wait to be accounted")
    assert human_wait_seconds(route) == 0.0, "nothing is accounted under the route key"
    approval.resolve_gateway_approval(route, "deny")
