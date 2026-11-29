"""A plugin wake scheduled from a delegated child's callback runs as the owner's FIFO turn, not as the child."""
from __future__ import annotations

import asyncio

import pytest

from agent.async_utils import safe_schedule_threadsafe
from agent.delegation_context import delegated_child_context, is_delegated_child_context, owner_session_context
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_context import get_session_env
from gateway.session_ingress_context import native_callback, register_transport_home
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from approval import context as approval_context

CHILD_ROUTE = "route#delegation-review:child-1"


@pytest.mark.asyncio
async def test_wake_admitted_from_a_child_callback_dispatches_as_the_owner(tmp_path, monkeypatch):
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    monkeypatch.setattr("gateway.session_bot._watch_reply", lambda *args: None)
    # The seed input creates the authoritative route; only the wake's drain is under test.
    schedule = SessionAuthority._schedule
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    db = storage_handle(tmp_path)
    runner.session_store._db = runner._session_db = db
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="identity", persistence=db)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))

    async def send(*_args, **_kwargs):
        return SendResult(success=True, message_id="sent")

    adapter.send = send
    runner.adapters = {Platform.DISCORD: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    source = adapter.build_source(chat_id="42", chat_type="dm", user_id="42")
    seed = MessageEvent(text="seed", source=source, message_id="seed")
    try:
        with native_callback(runner, seed, tmp_path):
            await authority.admit_native(seed)
        route = runner.session_store._generate_session_key(source)
        sid = runner.session_store.peek_session_id(route)
        seen = []

        async def dispatch(event):
            seen.append((event.text, is_delegated_child_context(), approval_context.get_current_approval_route(),
                         get_session_env("HERMES_SESSION_ID")))
            return "dispatched"

        runner._handle_message = dispatch
        authority._schedule = schedule.__get__(authority, SessionAuthority)
        loop = asyncio.get_running_loop()
        runner._gateway_loop, runner._running = loop, True
        wake = MessageEvent(text="wake", source=source, internal=True,
                            metadata={"gateway_session_key": route, "gateway_session_id": sid})

        def child_callback():
            token = approval_context.bind_approval_route(CHILD_ROUTE)
            try:
                with delegated_child_context("child-session"):
                    return safe_schedule_threadsafe(authority.admit_automation(adapter, wake, "wake-1"), loop)
            finally:
                approval_context.reset_approval_route(token)

        future = await asyncio.to_thread(child_callback)
        assert (await asyncio.wrap_future(future)).admission_id
        await asyncio.wait_for(asyncio.shield(authority.sessions[sid].task), timeout=30)
        assert seen[-1] == ("wake", False, route, sid)
    finally:
        pass  # the handle is closed by the imported close_storage_handles fixture


def test_owner_scope_hands_the_child_its_own_identity_back_when_the_turn_raises():
    token = approval_context.bind_approval_route(CHILD_ROUTE)
    try:
        with delegated_child_context("child-session"):
            with pytest.raises(RuntimeError), owner_session_context("root", session_key="route"):
                assert not is_delegated_child_context() and get_session_env("HERMES_SESSION_ID") == "root"
                assert approval_context.get_current_approval_route() == "route"
                raise RuntimeError("the owner's turn failed")
            assert is_delegated_child_context() and get_session_env("HERMES_SESSION_ID") == "child-session"
            assert approval_context.get_current_approval_route() == CHILD_ROUTE
    finally:
        approval_context.reset_approval_route(token)
