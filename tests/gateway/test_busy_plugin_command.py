"""A plugin slash command registered ``busy_policy="dispatch"`` runs while the chat's agent turn is running; any other
does not. The fork's earlier ``busy_safe=True`` spelling is gone: plugins use upstream's ``busy_policy``."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import hermes_cli.plugins as hp
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _runner():
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")})
    adapter = MagicMock()
    adapter.send = AsyncMock()
    adapter._send_with_retry = AsyncMock(return_value=SimpleNamespace(success=True, message_id="r1"))
    adapter._unwrap_ephemeral = lambda r: (r, 0) if isinstance(r, str) else (None, 0)
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
    runner._busy_ack_ts = {}
    runner._draining = False
    runner.session_store = None
    runner._is_user_authorized = lambda _source: True
    runner._busy_input_mode = runner._busy_text_mode = "interrupt"
    return runner, adapter


def _event(text):
    source = SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", user_name="t", chat_type="dm")
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source, message_id="m1")


@pytest.mark.parametrize("dispatch", [True, False])
def test_only_a_dispatch_plugin_command_runs_mid_turn(monkeypatch, dispatch):
    from hermes_cli.plugins import plugin_command_runs_mid_turn, registered_plugin_command
    manager = hp.PluginManager()
    monkeypatch.setattr(hp, "_plugin_manager", manager)
    monkeypatch.setattr(hp, "_ensure_plugins_discovered", lambda: manager)
    ctx = hp.PluginContext(hp.PluginManifest(name="p", key="p", source="user"), manager)
    calls = []
    ctx.register_command("answer-it", lambda raw_args, **kw: calls.append(raw_args) or "answered",
                         busy_policy="dispatch" if dispatch else None)
    # the busy handler runs a dispatch command mid-turn; anything else keeps queue/interrupt
    assert plugin_command_runs_mid_turn(registered_plugin_command("answer-it")) is dispatch
    assert plugin_command_runs_mid_turn(registered_plugin_command("not-a-command")) is False
    runner, adapter = _runner()
    event = _event("/answer-it abc")
    key = runner._session_key_for_source(event.source)
    handled, reply = asyncio.run(runner._hm_busy_slash_or_photo(event, event.source, key))
    if dispatch:
        assert (handled, reply, calls) == (True, "answered", ["abc"])
    else:
        assert (handled, calls) == (False, [])  # stock busy handling is untouched


def test_an_internal_event_cannot_trigger_a_busy_plugin_command(monkeypatch):
    manager = hp.PluginManager()
    monkeypatch.setattr(hp, "_plugin_manager", manager)
    monkeypatch.setattr(hp, "_ensure_plugins_discovered", lambda: manager)
    ctx = hp.PluginContext(hp.PluginManifest(name="p", key="p", source="user"), manager)
    calls = []
    ctx.register_command("answer-it", lambda raw_args, **kw: calls.append(raw_args) or "answered",
                         busy_policy="dispatch")
    runner, _adapter = _runner()
    event = _event("/answer-it abc")
    event.allow_gateway_control = False
    handled, _ = asyncio.run(runner._hm_busy_slash_or_photo(event, event.source, "k"))
    assert (handled, calls) == (False, [])


def test_register_command_takes_upstreams_busy_policy_only(monkeypatch):
    manager = hp.PluginManager()
    ctx = hp.PluginContext(hp.PluginManifest(name="p", key="p", source="user"), manager)
    with pytest.raises(TypeError):
        ctx.register_command("answer-it", lambda raw_args, **kw: None, busy_safe=True)
    ctx.register_command("answer-it", lambda raw_args, **kw: None, busy_policy="dispatch")
    entry = manager._plugin_commands["answer-it"]
    assert entry["busy_policy"] == "dispatch" and "busy_safe" not in entry
