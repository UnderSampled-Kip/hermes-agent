"""Matrix /compress follows the conversation's CONFIGURED compaction, not "native for every external runtime".

The configured route's compactor is the engine (an ordinary route's Hermes compressor/context engine, or a native
runtime's own compactor on its authoritative session); ``compression.auto`` (native | hermes | off) only schedules
automatic passes and never forbids a manual one. A configuration the runtime cannot honour, or an agent that is
currently on another route, is refused before any attempt: no other compactor is substituted and nothing is counted.
Real AIAgent + SessionDB + a plugin ``NativeRuntime`` loaded through the plugin manager; no network.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

MODE = "probe_runtime"
SID = "sess-configured"
KEY = "agent:main:matrix:dm:!room"

_PLUGIN = '''
from types import SimpleNamespace
from agent.native_runtime_host import NativeRuntime
CALLS = []
class Probe(NativeRuntime):
    name, api_mode, session_attr = 'probe_runtime', %r, '_probe_session'
    display_name = 'Probe'
    def eligible(self, provider, requested_provider=''): return True
    def compaction_policy_error(self, policy):
        if policy.mode == 'native' and policy.token_limit is not None and policy.token_limit < 100000:
            return 'Probe native compaction needs threshold_tokens >= 100000'
        return None
    def run_native_turn(self, host, **turn):
        raise AssertionError('no turn in these tests')
    def compact_native(self, host, messages, task_id):
        def operation():
            CALLS.append(task_id)
            return SimpleNamespace(error=None, interrupted=False, compacted=True, no_op_reason=None)
        return operation
def register(ctx):
    ctx.register_runtime_provider(Probe())
''' % MODE


def _write_config(home: Path, compression: dict) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["runtime-probe"]}, "compression": compression}))


@pytest.fixture
def probe(tmp_path, monkeypatch):
    import sys

    from agent.agent_runtime import get_runtime
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager
    home = tmp_path / "profile"
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe", "version": "0.1.0"}))
    (root / "__init__.py").write_text(_PLUGIN)
    _write_config(home, {})
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    discover_plugins()
    manager = get_plugin_manager()
    try:
        runtime = get_runtime(MODE)
        assert runtime is not None
        yield SimpleNamespace(home=home, calls=sys.modules[type(runtime).__module__].CALLS)
    finally:
        manager.unload()
        _reset_plugin_managers_for_tests()


def _db(tmp_path):
    from hermes_state import SessionDB
    db = SessionDB(Path(tmp_path) / "state.db")
    db.create_session(SID, "matrix")
    for role, text in (("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d")):
        db.append_message(SID, role, text)
    return db


def _agent(db, api_mode=MODE):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=api_mode, model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], session_db=db,
                    session_id=SID)
    agent._spawn_background_review = lambda **kw: None
    agent.compression_checkpoint_required = False
    return agent


def _host(agent, api_mode=MODE, build=None):
    from gateway.slash_commands import GatewaySlashCommandsMixin

    class Host(GatewaySlashCommandsMixin):
        pass

    host = Host()
    host._agent_cache = {KEY: (agent, 0.0)} if agent is not None else {}
    host._agent_cache_lock, host._running_agents, host.built = None, {}, []
    host._session_key_for_source = lambda source: KEY
    host._resolve_session_agent_runtime = lambda **kw: ("m1", {"api_mode": api_mode, "api_key": "stub"})
    host._resolve_session_reasoning_config = lambda **kw: None

    async def in_executor(fn):
        return await asyncio.get_running_loop().run_in_executor(None, fn)

    async def build_agent(session_id, model, runtime_kwargs):
        host.built.append(runtime_kwargs.get("api_mode"))
        if build is None:
            raise AssertionError("no temporary agent expected")
        return build()

    async def cleanup(agent, **kw):
        pass
    host._run_in_executor_with_context = in_executor
    host._build_manual_compression_agent = build_agent
    host._cleanup_agent_resources_off_loop = cleanup
    return host


def _compress(host, args=""):
    from agent.conversation_compression_manual import parse_compress_args
    return asyncio.run(host._run_manual_compression(
        SimpleNamespace(platform=None), SimpleNamespace(session_id=SID), [{"role": "user", "content": "x"}] * 4,
        parse_compress_args(args)))


@pytest.mark.parametrize("auto", [None, "native", "hermes", "off"])  # off: automatic passes; manual still runs
def test_native_runtime_manual_compress_uses_its_configured_compactor_in_every_auto_mode(probe, tmp_path, auto):
    _write_config(probe.home, {} if auto is None else {"auto": auto})
    db = _db(tmp_path)
    agent = _agent(db)
    try:
        rows = [m["content"] for m in db.get_messages(SID)]
        reply = _compress(_host(agent))
        assert "Probe compacted this conversation" in reply, reply
        assert probe.calls == [SID]  # the runtime's own compactor, exactly once
        assert agent.context_compressor.compression_count == 1  # counted after the runtime confirmed it
        assert [m["content"] for m in db.get_messages(SID)] == rows  # no Hermes summary, mirror unchanged
    finally:
        agent.close()
        db.close()


def test_configuration_the_runtime_cannot_honour_is_refused_not_replaced(probe, tmp_path):
    db = _db(tmp_path)
    agent = _agent(db)  # warm agent built under the earlier, valid configuration
    try:
        _write_config(probe.home, {"auto": "native", "threshold_tokens": 5000})
        reply = _compress(_host(agent))
        assert "Not compacted" in reply and "invalid for Probe" in reply and ">= 100000" in reply, reply
        assert probe.calls == []  # no native attempt under a stale policy, no Hermes summary instead
        assert agent.context_compressor.compression_count == 0
    finally:
        agent.close()
        db.close()


def test_agent_on_another_route_is_refused_without_running_another_compactor(probe, tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, api_mode="chat_completions")  # e.g. a fallback route still cached for the conversation
    attempted = []
    real = agent._compress_context
    agent._compress_context = lambda *a, **kw: (attempted.append(kw), real(*a, **kw))[1]
    try:
        reply = _compress(_host(agent))
        assert attempted == []  # the Hermes compressor never ran in place of the configured native compactor
        assert probe.calls == []
        assert "couldn't compact" in reply and "currently on" in reply, reply
        assert agent.context_compressor.compression_count == 0
    finally:
        agent.close()
        db.close()


def test_ordinary_route_keeps_its_configured_hermes_compressor_path(probe, tmp_path):
    from agent.auto_compaction import manual_compaction
    _write_config(probe.home, {"auto": "native"})  # accepted on ordinary routes: Hermes' own compressor
    assert manual_compaction({"auto": "native"}, "chat_completions").engine == "hermes"
    assert manual_compaction({}, MODE).engine == "native"

    class HermesPath(Exception):
        pass

    def build():
        raise HermesPath()
    host = _host(None, api_mode="chat_completions", build=build)
    with pytest.raises(HermesPath):
        _compress(host)
    assert host.built == ["chat_completions"] and probe.calls == []  # the existing Hermes manual path
