"""``PluginContext.present_approval``: an already-pending broker request shown on the chat's native card.

Real: the session store, ``hermes_cli``/``gateway`` plugin-message hand-off, the approval broker's queue
and resolution, and ``MatrixAdapter`` prompt construction, reaction dispatch (``_on_reaction``),
authorization, offered-choice and expiry checks. Faked: Matrix's outbound ``send``/``_send_reaction``.
"""

import asyncio
import contextvars
import time
import types
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_context import scoped_session_key
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from approval import gate as approval
from approval.gateway_wait import _ApprovalEntry

ROOM, OWNER = "!room:hs", "@owner:hs"


class _TextOnlyAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.MATRIX)
        self.sent = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content))
        return SendResult(success=True, message_id=f"t{len(self.sent)}")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


def _matrix(monkeypatch, outcome=None):
    from plugins.platforms.matrix import adapter as matrix_adapter
    monkeypatch.setattr(matrix_adapter, "_extra_or_secret",
                        lambda extra, key, _env, default="", **_kw: (extra or {}).get(key, default))
    adapter = matrix_adapter.MatrixAdapter(PlatformConfig(enabled=True, token="t", extra={
        "homeserver": "https://hs.invalid", "user_id": "@bot:hs", "allowed_users": f"{OWNER},@other:hs"}))
    adapter._client = object()
    adapter._user_id = "@bot:hs"
    adapter.sent, adapter.seeded = [], []

    async def send(chat_id, content, reply_to=None, metadata=None):
        adapter.sent.append((chat_id, content, reply_to))
        if outcome is not None and reply_to is None:
            return await outcome()
        return SendResult(success=True, message_id=f"$card-{len(adapter.sent)}")

    async def send_reaction(chat_id, message_id, emoji):
        adapter.seeded.append(emoji)
        return f"$seed-{len(adapter.seeded)}"
    adapter.send, adapter._send_reaction = send, send_reaction
    return adapter


def _setup(tmp_path, adapter):
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    entry = store.get_or_create_session(SessionSource(
        platform=Platform.MATRIX, chat_id=ROOM, chat_type="dm", user_id=OWNER, user_name="o"))
    other = store.get_or_create_session(SessionSource(
        platform=Platform.MATRIX, chat_id="!other:hs", chat_type="dm", user_id="@other:hs", user_name="x"))
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner.adapters = {Platform.MATRIX: adapter}
    runner._profile_adapters = {}
    runner._gateway_loop = asyncio.get_running_loop()
    runner._running = True
    runner._is_user_authorized = MagicMock(return_value=True)
    ctx = PluginContext(PluginManifest(name="review", key="review", source="user"), PluginManager())
    return runner, ctx, entry.session_key, other.session_key


def _pend(route, command="python3 probe.py"):
    entry = _ApprovalEntry({"command": command, "description": "child reason"})
    with approval._lock:
        approval._gateway_queues.setdefault(route, []).append(entry)
    return entry


async def _present(ctx, session_key, request_id, route, **kw):
    """On a worker thread with the conversation bound, as the plugin's hook/tool does."""
    def bound():
        with scoped_session_key(session_key):
            return ctx.present_approval(request_id, route, **kw)
    return await asyncio.to_thread(contextvars.copy_context().run, bound)


async def _react(adapter, target, key, sender=OWNER):
    await adapter._on_reaction(types.SimpleNamespace(
        sender=sender, event_id=f"$r-{time.monotonic_ns()}", room_id=ROOM,
        content={"m.relates_to": {"event_id": target, "key": key}}))


@pytest.fixture(autouse=True)
def _broker():
    approval._gateway_queues.clear()
    approval._gateway_notify_cbs.clear()
    yield
    approval._gateway_queues.clear()
    approval._gateway_notify_cbs.clear()


@pytest.fixture
def owned():
    with patch.object(GatewayRunner, "_plugin_messaging_session_owned", return_value=True):
        yield


@pytest.mark.asyncio
async def test_sub_route_card_offers_once_and_deny_and_only_the_exact_reaction_resolves(tmp_path, monkeypatch, owned):
    adapter = _matrix(monkeypatch)
    runner, ctx, key, _other = _setup(tmp_path, adapter)
    route = f"{key}#delegation-review:d1"
    target, sibling = _pend(route, "curl https://example.org"), _pend(route, "rm -rf scratch")
    rid = target.data["request_id"]
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        result = await _present(ctx, key, rid, route, annotation="Task: fetch", fallback_text="TEXT CARD")
    assert result["status"] == "sent" and result["ok"] is True, result
    assert len(adapter.sent) == 1 and "TEXT CARD" not in adapter.sent[0][1]
    card = adapter.sent[0][1]
    assert "curl https://example.org" in card and "Task: fetch" in card
    # Typed !approve answers the chat's own session queue, never this sub-route: it must not be offered.
    assert "!approve" not in card
    assert adapter.seeded == ["✅", "❌"]
    event_id, prompt = next(iter(adapter._approval_prompts_by_event.items()))
    assert (prompt.session_key, prompt.request_id, prompt.requester_user_id) == (route, rid, OWNER)

    for sender, key_ in [("@bot:hs", "✅"), ("@other:hs", "✅"), (OWNER, "🌀"), (OWNER, "♾️"), (OWNER, "♾")]:
        await _react(adapter, event_id, key_, sender)
    assert target.result is None and not target.event.is_set()
    assert {d["request_id"] for d in approval.list_gateway_approvals(route)} == {rid, sibling.data["request_id"]}

    await _react(adapter, event_id, "✅")
    assert target.result == "once" and target.event.is_set()
    assert sibling.result is None, "a card resolves only the request it carries"
    assert [d["request_id"] for d in approval.list_gateway_approvals(route)] == [sibling.data["request_id"]]
    assert event_id not in adapter._approval_prompts_by_event
    for task in list(adapter._reaction_redaction_tasks):
        task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["other_session", "other_session_sub_route", "prefix_without_separator"])
async def test_a_route_outside_the_bound_conversation_is_refused_without_sending(tmp_path, monkeypatch, owned, which):
    adapter = _matrix(monkeypatch)
    runner, ctx, key, other = _setup(tmp_path, adapter)
    route = {"other_session": other, "other_session_sub_route": f"{other}#delegation-review:d9",
             "prefix_without_separator": f"{key}x"}[which]
    foreign = _pend(route)
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        result = await _present(ctx, key, foreign.data["request_id"], route, fallback_text="TEXT")
    assert (result["ok"], result["error"]) == (False, "foreign_route"), result
    assert adapter.sent == [] and adapter._approval_prompts_by_event == {}
    assert foreign.result is None


@pytest.mark.asyncio
async def test_only_a_surface_without_native_approvals_gets_the_text_fallback(tmp_path, owned):
    adapter = _TextOnlyAdapter()
    runner, ctx, key, _other = _setup(tmp_path, adapter)
    route = f"{key}#delegation-review:d1"
    target = _pend(route)
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        result = await _present(ctx, key, target.data["request_id"], route, fallback_text="TEXT CARD")
    assert (result["ok"], result["status"]) == (True, "fallback")
    assert adapter.sent == [(ROOM, "TEXT CARD")]
    assert target.result is None, "presenting never answers"


def _declined():
    from gateway.relay.egress import EGRESS_DECLINE_CODE, declined_send
    sent = SendResult(success=False, error="declined", raw_response={"success": False, "code": EGRESS_DECLINE_CODE})
    assert declined_send(sent)
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, ok, status", [
    ("declined", False, None), ("failed", False, None), ("raises", False, None), ("ambiguous", True, "ambiguous")])
async def test_native_send_outcomes_never_fall_back_to_text_or_resend(tmp_path, monkeypatch, owned, mode, ok, status):
    async def outcome():
        if mode == "raises":
            raise ConnectionError("homeserver unreachable")
        if mode == "declined":
            return _declined()
        if mode == "ambiguous":
            return SendResult(success=False, error="timed out after write", raw_response={"ambiguous": True})
        return SendResult(success=False, error="M_FORBIDDEN")
    adapter = _matrix(monkeypatch, outcome)
    runner, ctx, key, _other = _setup(tmp_path, adapter)
    route = f"{key}#delegation-review:d1"
    target = _pend(route)
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        result = await _present(ctx, key, target.data["request_id"], route, fallback_text="TEXT CARD")
    assert result["ok"] is ok, result
    if status:
        assert result["status"] == status
    else:
        assert result["error"] in {"declined", "send_failed"}, result
    assert len(adapter.sent) == 1 and adapter.sent[0][1] != "TEXT CARD"
    assert adapter._approval_prompts_by_event == {} and target.result is None


@pytest.mark.asyncio
async def test_expired_or_withdrawn_cards_grant_nothing(tmp_path, monkeypatch, owned):
    adapter = _matrix(monkeypatch)
    runner, ctx, key, _other = _setup(tmp_path, adapter)
    expired_route, stopped_route = f"{key}#delegation-review:old", f"{key}#delegation-review:stopped"
    expired, stopped = _pend(expired_route), _pend(stopped_route)
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        for entry, route in ((expired, expired_route), (stopped, stopped_route)):
            assert (await _present(ctx, key, entry.data["request_id"], route))["status"] == "sent"
    by_route = {p.session_key: e for e, p in adapter._approval_prompts_by_event.items()}

    adapter._approval_prompts_by_event[by_route[expired_route]].expires_at = time.monotonic() - 1
    await _react(adapter, by_route[expired_route], "✅")
    assert expired.result is None and by_route[expired_route] not in adapter._approval_prompts_by_event

    # The unit stopped: its route is withdrawn and the waiter woken without an answer (fail closed).
    approval.unregister_gateway_notify(stopped_route)
    assert stopped.event.is_set() and stopped.result is None
    await _react(adapter, by_route[stopped_route], "✅")
    assert stopped.result is None and approval.list_gateway_approvals(stopped_route) == []
    for task in list(adapter._reaction_redaction_tasks):
        task.cancel()


@pytest.mark.asyncio
async def test_a_request_id_not_pending_on_that_route_sends_nothing(tmp_path, monkeypatch, owned):
    adapter = _matrix(monkeypatch)
    runner, ctx, key, other = _setup(tmp_path, adapter)
    route = f"{key}#delegation-review:d1"
    _pend(route)
    elsewhere = _pend(f"{other}#delegation-review:d2")  # a real id, but pending on another route
    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        for rid in ("0" * 32, elsewhere.data["request_id"]):
            result = await _present(ctx, key, rid, route, fallback_text="TEXT")
            assert (result["ok"], result["error"]) == (False, "not_pending"), result
    assert adapter.sent == []
