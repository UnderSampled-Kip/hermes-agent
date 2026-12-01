"""A background delegate_task call from a Matrix DM, still running at delegation.status_after_seconds, wakes that
conversation ONCE through the gateway's own completion watcher and session FIFO.

Real: delegate_task dispatch, the async registry, the gateway watcher, ownership pre-flight, the session authority's
FIFO and its drain. Scripted: the children (no inference), the parent's turn (``execute_finite_admission``) and the
outgoing Matrix send. The status clock is controlled: no real ten-minute wait.
"""

import asyncio
import json
import threading
from unittest.mock import MagicMock, patch

import pytest

import hermes_yaml as yaml
import agent.subagents.background as ad
from tests.tools.test_async_delegation_status_notice import ManualTimer
from tests.tools.test_delegate_continue import _ScriptedModel
from terminal_backends.process_registry import process_registry

ROOM, USER = "!dm:example.org", "@owner:example.org"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    ad._reset_for_tests()
    ManualTimer.armed = []
    monkeypatch.setattr(ad, "_StatusTimer", ManualTimer)
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()
    yield
    ad._reset_for_tests()


def _opt_in(seconds):
    from hermes_constants import get_hermes_home
    path = get_hermes_home() / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"delegation": {"status_after_seconds": seconds}}))


class _Gate:
    """Children that run until the test releases them."""

    def __init__(self):
        self.model, self.release = _ScriptedModel(), threading.Event()

    def __call__(self, **kw):
        child = self.model(**kw)
        child._delegate_last_cwd = None  # a scripted child ran no terminal
        done = child.run_conversation.side_effect

        def run_conversation(user_message, **rest):
            self.release.wait(10)
            return done(user_message, **rest)
        child.run_conversation.side_effect = run_conversation
        return child


async def _gateway(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    from plugins.platforms.matrix.adapter import MatrixAdapter

    turns, sent = [], []

    async def model_turn(event):  # the parent's turn: records its input, answers in one line
        turns.append(event.text if isinstance(event.text, str) else "")
        text = turns[-1]
        return ("Progress: still working on it." if "STILL RUNNING" in text else
                "Done: the result is in." if "COMPLETE" in text else "Hi.")
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", USER)
    runner = GatewayRunner(GatewayConfig())
    runner._handle_message = model_turn
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="fixture-token",
                                           extra={"homeserver": "https://hs.invalid", "user_id": "@bot:example.org"}))

    async def send(chat_id, content, *args, **kwargs):  # outgoing Matrix: recorded, never sent
        from gateway.platforms.base import SendResult
        sent.append((chat_id, content))
        return SendResult(success=True, message_id=f"$sent{len(sent)}")
    adapter.send = send
    runner.adapters = {Platform.MATRIX: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="status-wake")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id=ROOM, chat_type="dm", user_id=USER)
    human = MessageEvent(text="hello", source=source, message_id="$human")
    with native_callback(runner, human, get_hermes_home()):
        await authority.admit_native(human)
    key = runner.session_store._generate_session_key(source)
    sid = runner.session_store.peek_session_id(key)
    await _settle(lambda: sent == [(ROOM, "Hi.")])  # the human's turn ran and its reply went out
    return runner, authority, adapter, key, sid, turns, sent


def _parent(sid):
    import threading as _t
    from persistence_assembly import open_persistence, profile_scope
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "k", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "parent-model", "matrix"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent.session_id, parent._delegate_depth, parent._interrupt_requested = sid, 0, False
    parent.enabled_toolsets, parent.disabled_toolsets, parent.tools = ["terminal", "file"], [], []
    parent._session_db = parent.persistence = open_persistence(profile_scope())
    parent._active_children, parent._active_children_lock = [], _t.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    return parent


def _dispatch(key, sid, tasks, gate):
    """delegate_task(background=True) as the Matrix DM's turn makes it: that conversation's session bound."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from approval.context import reset_current_session_key, set_current_session_key
    from agent.subagents.spawn import delegate_task
    tokens = set_session_vars(platform="matrix", chat_id=ROOM, chat_type="dm", user_id=USER, session_key=key,
                              session_id=sid)
    approval = set_current_session_key(key)
    try:
        with patch("run_agent.AIAgent", side_effect=gate):
            out = json.loads(delegate_task(tasks=tasks, background=True, parent_agent=_parent(sid)))
    finally:
        reset_current_session_key(approval)
        clear_session_vars(tokens)
    assert out["status"] == "dispatched", out
    return out


async def _settle(done, timeout=15.0):
    for _ in range(int(timeout / 0.05)):
        if done():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("condition not reached")


async def _watch(runner):
    """The gateway's own completion watcher (its 3 s start-up wait included), stopped by the test."""
    runner._running = True
    return asyncio.create_task(runner._async_delegation_watcher(interval=0.05))


def _rows(authority, sid):
    return authority.persistence.admissions.list(session_id=sid, pending_only=False)


def _status_rows(authority, sid):
    def identity(row):
        try:
            return json.loads(row.request_id or "[]")
        except ValueError:
            return []  # a person's message id
    return [r for r in _rows(authority, sid) if identity(r)[-1:] == ["status"]]


async def _stop(runner, watcher, gate):
    gate.release.set()
    runner._running = False
    watcher.cancel()
    await asyncio.gather(watcher, return_exceptions=True)
    await runner._cancel_process_completion_batch_tasks()


@pytest.mark.asyncio
async def test_running_call_gets_one_status_turn_then_its_ordinary_final(monkeypatch):
    _opt_in(600)
    runner, authority, adapter, key, sid, turns, sent = await _gateway(monkeypatch)
    gate = _Gate()
    out = _dispatch(key, sid, [{"goal": "survey the repo"}], gate)
    watcher = await _watch(runner)
    try:
        (timer,) = ManualTimer.armed
        assert 599 < timer.interval <= 600  # counted from admission
        timer.fire()  # ten minutes later, still running
        await _settle(lambda: len(sent) == 2)
        assert "STILL RUNNING" in turns[-1] and out["delegation_id"] in turns[-1]
        assert sent[-1] == (ROOM, "Progress: still working on it.")
        (row,) = _status_rows(authority, sid)
        assert row.principal_id == "automation:" + key and (row.status, row.outcome) == ("terminal", "completed")
        timer.fire()  # never a second status turn
        gate.release.set()
        await _settle(lambda: len(sent) == 3)
        assert "COMPLETE" in turns[-1] and sent[-1] == (ROOM, "Done: the result is in.")
        assert ad.get_durable_delegation(out["delegation_id"])["delivery_state"] == "delivered"
        await asyncio.sleep(0.3)
        assert len(sent) == 3 and len(_status_rows(authority, sid)) == 1
    finally:
        await _stop(runner, watcher, gate)


@pytest.mark.asyncio
async def test_call_that_finishes_first_never_wakes_for_status(monkeypatch):
    _opt_in(600)
    runner, authority, adapter, key, sid, turns, sent = await _gateway(monkeypatch)
    gate = _Gate()
    out = _dispatch(key, sid, [{"goal": "quick look"}], gate)
    watcher = await _watch(runner)
    try:
        gate.release.set()
        await _settle(lambda: len(sent) == 2)
        (timer,) = ManualTimer.armed
        assert timer.cancelled
        ad._status_notice_due(out["delegation_id"])  # a fire racing the cancel
        await asyncio.sleep(0.5)
        assert len(sent) == 2 and not _status_rows(authority, sid) and "COMPLETE" in turns[-1]
    finally:
        await _stop(runner, watcher, gate)


@pytest.mark.asyncio
async def test_finish_between_fire_and_consumption_withdraws_the_queued_status(monkeypatch):
    """The status is admitted behind a busy turn; the call finishes before that turn ends: the queued status is
    withdrawn when the final lands, and the final runs as the ordinary next turn."""
    _opt_in(600)
    runner, authority, adapter, key, sid, turns, sent = await _gateway(monkeypatch)
    busy, release_busy = asyncio.Event(), asyncio.Event()
    inner = runner._handle_message

    async def slow_first(event):
        if event.text == "hold the session":
            busy.set()
            await release_busy.wait()
        return await inner(event)
    runner._handle_message = slow_first
    gate = _Gate()
    _dispatch(key, sid, [{"goal": "slow work"}], gate)
    from gateway.platforms.event import MessageEvent
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    hold = MessageEvent(text="hold the session", source=adapter.build_source(chat_id=ROOM, chat_type="dm", user_id=USER),
                        message_id="$hold")
    with native_callback(runner, hold, get_hermes_home()):
        await authority.admit_native(hold)
    await asyncio.wait_for(busy.wait(), 10)
    watcher = await _watch(runner)
    try:
        ManualTimer.armed[0].fire()
        await _settle(lambda: any(r.status == "queued" for r in _status_rows(authority, sid)))
        gate.release.set()  # finishes while its status waits behind the busy turn
        await _settle(lambda: _status_rows(authority, sid)[0].status != "queued")
        (withdrawn,) = _status_rows(authority, sid)
        assert (withdrawn.status, withdrawn.outcome) == ("terminal", "cancelled")  # withdrawn, never claimed
        release_busy.set()
        await _settle(lambda: len(sent) == 3)
        assert not any("STILL RUNNING" in t for t in turns) and "COMPLETE" in turns[-1]
    finally:
        release_busy.set()
        await _stop(runner, watcher, gate)


@pytest.mark.asyncio
async def test_default_config_arms_nothing(monkeypatch):
    runner, authority, adapter, key, sid, turns, sent = await _gateway(monkeypatch)
    gate = _Gate()
    _dispatch(key, sid, [{"goal": "survey"}], gate)
    try:
        assert ManualTimer.armed == []
    finally:
        gate.release.set()


@pytest.mark.asyncio
async def test_conversation_closed_by_new_gets_no_status(monkeypatch):
    """A status for a conversation the user left with /new never lands in the new one (stale owner)."""
    _opt_in(600)
    runner, authority, adapter, key, sid, turns, sent = await _gateway(monkeypatch)
    gate = _Gate()
    out = _dispatch(key, sid, [{"goal": "survey"}], gate)
    watcher = await _watch(runner)
    try:
        from gateway.platforms.event import MessageEvent
        source = adapter.build_source(chat_id=ROOM, chat_type="dm", user_id=USER)
        await runner._handle_reset_command(MessageEvent(text="/new", source=source, message_id="$new"))
        new_sid = runner.session_store.peek_session_id(key)
        assert new_sid and new_sid != sid
        # The scripted child ignores the stop /new sends, so the call is still running when its timer fires.
        assert ad.status_call_running(out["delegation_id"])
        ManualTimer.armed[0].fire()
        await asyncio.sleep(4)
        assert len(sent) == 1 and not any("STILL RUNNING" in t for t in turns)
        assert not _status_rows(authority, sid) and not _status_rows(authority, new_sid)
    finally:
        await _stop(runner, watcher, gate)
