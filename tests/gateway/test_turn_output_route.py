"""Opt-in routing of a bound turn's completed commentary (``turn_output_route`` middleware).

Real pieces: a plugin discovered from a plugin directory under capability consent, the real
``TurnRunner._setup_stream_consumer`` and the real ``GatewayStreamConsumer`` over an adapter that records
every preview send/edit. Only the model is replaced, by the calls an agent makes to its callbacks.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, StreamingConfig
from gateway.run_turn_runner import TurnRunner
from gateway.stream_consumer import StreamConsumerConfig
from hermes_cli.plugins import PluginManager
from tests.waiting import async_wait_until

PLUGIN = '''
from gateway.turn_output_route import TurnOutputRoute

SEGMENTS = []
FACTS = []
MODE = {"fail": False}

def sink(seg):
    if MODE["fail"]:
        raise RuntimeError("room unreachable")
    SEGMENTS.append(seg)
    return True

def register(ctx):
    def resolve(**facts):
        FACTS.append(facts)
        if facts["session_key"] != "agent:main:matrix:dm:bound":
            return None
        return TurnOutputRoute(route_id="room-x", commentary=sink)
    ctx.register_middleware("turn_output_route", resolve)
'''


class PreviewAdapter:
    """A Matrix-like adapter: editable previews, so a leaked commentary delta would show as send + edits."""
    SUPPORTS_MESSAGE_EDITING = True
    MAX_MESSAGE_LENGTH = 4000
    REQUIRES_EDIT_FINALIZE = False

    def __init__(self):
        self.ops = []

    async def send(self, chat_id, content, reply_to=None, metadata=None, **kw):
        self.ops.append(("send", content))
        return SimpleNamespace(success=True, message_id=f"m{len(self.ops)}")

    async def edit_message(self, chat_id, message_id, content, **kw):
        self.ops.append(("edit", content))
        return SimpleNamespace(success=True, message_id=message_id)


@pytest.fixture()
def route_plugin(tmp_path, monkeypatch):
    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "route_plugin"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "route_plugin", "version": "0.1.0"}))
    (plugin_dir / "__init__.py").write_text(PLUGIN)
    monkeypatch.setenv("HERMES_HOME", str(home))

    def grant(granted: bool):
        cfg = {"plugins": {"enabled": ["route_plugin"]}}
        if granted:
            cfg["plugins"]["entries"] = {"route_plugin": {"granted_capabilities": ["gateway.turn_output_route"]}}
        (home / "config.yaml").write_text(yaml.safe_dump(cfg))
        manager = PluginManager()
        manager.discover_and_load()
        monkeypatch.setattr("hermes_cli.plugins._delivery_manager", lambda: manager)
        module = next(m for m in manager._plugins.values() if m.manifest.name == "route_plugin").module
        module.SEGMENTS.clear()
        module.FACTS.clear()
        module.MODE["fail"] = False
        return module

    return grant


def _turn(adapter, *, session_key="agent:main:matrix:dm:bound", kind=None, heartbeat=False):
    ctx = SimpleNamespace(
        source=SimpleNamespace(platform=Platform.MATRIX, chat_id="!room", thread_id=None),
        mute_notification_reply=False, scheduled_heartbeat=heartbeat, streaming_tts_consumer_holder=[None],
        stream_consumer_holder=[None], interim_assistant_messages_enabled=True, user_config={},
        resolve_display_setting=lambda *a: True, _run_still_current=lambda: True, _voice_ack_guild=[None],
        _native_slack_task_cards=False, session_id="sid-1", session_key=session_key, progress_queue=None,
        persist_user_display_kind=kind, event_message_id=None, progress_queue_unused=None, _status_adapter=adapter, _status_thread_metadata=None, reply_expected=True)
    runner = SimpleNamespace(
        config=SimpleNamespace(streaming=StreamingConfig(enabled=True)),
        _delivery_adapter_for=lambda source: adapter,
        _build_stream_consumer_config=lambda *a, **k: (StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1), None))
    turn = object.__new__(TurnRunner)
    turn._ctx, turn._runner, turn._approval_owner = ctx, runner, None
    turn._send_status_text = lambda text, md, label: adapter.ops.append(("status", text))
    return turn, ctx


def test_no_listener_keeps_the_ordinary_stream_consumer_and_commentary_path():
    adapter = PreviewAdapter()
    turn, ctx = _turn(adapter)
    consumer, delta, interim, want = turn._setup_stream_consumer("matrix")
    assert consumer is not None and delta is not None and interim is not None and want is True


def test_ungranted_plugin_is_never_consulted(route_plugin):
    module = route_plugin(granted=False)
    turn, _ = _turn(PreviewAdapter())
    consumer, _delta, _interim, _want = turn._setup_stream_consumer("matrix")
    assert module.FACTS == [] and consumer is not None  # the grant gate sits in front of the resolver


def test_bound_turn_builds_no_preview_consumer_and_routes_each_completed_segment_once(route_plugin):
    module = route_plugin(granted=True)
    adapter = PreviewAdapter()
    turn, ctx = _turn(adapter)

    async def scenario():
        consumer, delta, interim, want = turn._setup_stream_consumer("matrix")
        assert consumer is None and ctx.stream_consumer_holder[0] is None and want is True
        # Provider streams commentary tokens, the agent then reports the completed message...
        if delta:
            for token in ("Checking ", "the room"):
                delta(token)
            delta(None)
        interim("Checking the room", already_streamed=True)
        interim("Second step done", already_streamed=False)
        interim("Checking the room", already_streamed=False)  # agent-level dedup lives upstream; segments still number
        await async_wait_until(lambda: len(module.SEGMENTS) == 3, what="the routed segments")

    asyncio.run(scenario())
    assert [s.text for s in module.SEGMENTS] == ["Checking the room", "Second step done", "Checking the room"]
    assert len({s.key for s in module.SEGMENTS}) == 3 and {s.turn_id for s in module.SEGMENTS} != {None}
    assert adapter.ops == []  # no preview, no commentary reached the origin chat
    fact = module.FACTS[0]
    assert (fact["session_key"], fact["platform"], fact["chat_id"], fact["session_id"]) == (
        "agent:main:matrix:dm:bound", "matrix", "!room", "sid-1")


def test_other_conversations_and_unkeyed_turns_are_unrouted(route_plugin):
    module = route_plugin(granted=True)
    turn, _ = _turn(PreviewAdapter(), session_key="agent:main:matrix:dm:someone-else")
    assert turn._setup_stream_consumer("matrix")[0] is not None
    turn, _ = _turn(PreviewAdapter(), session_key=None)
    assert turn._setup_stream_consumer("matrix")[0] is not None
    assert len(module.FACTS) == 1  # the unkeyed turn asked nobody


def test_silence_marker_commentary_is_not_routed_where_silence_is_allowed(route_plugin):
    module = route_plugin(granted=True)
    turn, ctx = _turn(PreviewAdapter(), kind="internal_notification")
    _c, _d, interim, _w = turn._setup_stream_consumer("matrix")
    interim("[SILENT]", already_streamed=False)
    assert module.SEGMENTS == []


def test_failed_delivery_is_dropped_and_never_falls_back_to_the_origin_chat(route_plugin, caplog):
    module = route_plugin(granted=True)
    adapter = PreviewAdapter()
    turn, _ = _turn(adapter)
    _c, _d, interim, _w = turn._setup_stream_consumer("matrix")
    module.MODE["fail"] = True
    interim("will fail", already_streamed=False)
    module.MODE["fail"] = False
    interim("recovers", already_streamed=False)
    assert [s.text for s in module.SEGMENTS] == ["recovers"] and adapter.ops == []
    assert "not committed" in caplog.text


@pytest.mark.parametrize("kwargs", [{"heartbeat": True}])
def test_scheduled_heartbeat_turns_are_never_routed(route_plugin, kwargs):
    module = route_plugin(granted=True)
    turn, _ = _turn(PreviewAdapter(), **kwargs)
    turn._setup_stream_consumer("matrix")
    assert module.FACTS == []


def test_revoking_the_grant_takes_effect_without_a_reload(route_plugin, tmp_path):
    module = route_plugin(granted=True)
    turn, _ = _turn(PreviewAdapter())
    assert turn._setup_stream_consumer("matrix")[0] is None
    import os
    from pathlib import Path
    cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({"plugins": {"enabled": ["route_plugin"]}}))
    turn, _ = _turn(PreviewAdapter())
    assert turn._setup_stream_consumer("matrix")[0] is not None
