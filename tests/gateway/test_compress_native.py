"""Manual /compress on a native runtime runs the conversation's configured compactor, reports its outcome once, and the
conversation's /stop reaches it.

``compression.auto`` only schedules automatic passes; it never forbids a manual one. A configuration the runtime cannot
honour, or an agent currently on another route, is refused before any attempt: no other compactor is substituted and
nothing is counted. Real AIAgent + SessionDB + the gateway's /compress and /stop handlers + a plugin ``NativeRuntime``
loaded through the plugin manager, whose operation waits until it is stopped; no network.
"""
import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from agent.conversation_compression_manual import compress_now, parse_compress_args
from agent.i18n import t

MODE = "probe_runtime"
SID = "sess-native-compress"
KEY = "agent:main:matrix:dm:!room"
OTHER_KEY = "agent:main:matrix:dm:!other"
ROWS = [{"role": "user", "content": "x"}] * 4

_PLUGIN = '''
import threading
from types import SimpleNamespace
from agent.native_runtime_host import NativeRuntime
CALLS, STATE = [], {"error": None, "block": False}
class Probe(NativeRuntime):
    name = api_mode = %r
    session_attr = '_probe_session'
    display_name = 'Probe'
    def eligible(self, provider, requested_provider=''): return True
    def compaction_policy_error(self, policy):
        if policy.mode == 'native' and policy.token_limit is not None and policy.token_limit < 100000:
            return 'Probe native compaction needs threshold_tokens >= 100000'
        return None
    def run_native_turn(self, host, **turn):
        raise AssertionError('no turn in these tests')
    def compact_native(self, host, messages, task_id):
        stopped = threading.Event()
        def operation():
            CALLS.append(task_id)
            STATE["running"].set()
            if STATE["block"]:
                stopped.wait(10)
            error = STATE["error"]
            return SimpleNamespace(error=error, interrupted=stopped.is_set(), compacted=error is None and not stopped.is_set(),
                                   no_op_reason=None)
        operation.request_interrupt = stopped.set
        return operation
def register(ctx):
    ctx.register_runtime_provider(Probe())
''' % MODE


def _write_config(home: Path, compression: dict) -> None:
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["runtime-probe"]}, "compression": compression}))


@pytest.fixture
def probe(tmp_path, monkeypatch):
    from agent.agent_runtime import get_runtime
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager
    home = tmp_path / "profile"
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe", "version": "0.1.0"}))
    (root / "__init__.py").write_text(_PLUGIN)
    _write_config(home, {"auto": "hermes"})
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    discover_plugins()
    manager = get_plugin_manager()
    try:
        module = sys.modules[type(get_runtime(MODE)).__module__]
        module.STATE.update(error=None, block=False, running=threading.Event())
        yield SimpleNamespace(home=home, calls=module.CALLS, state=module.STATE)
    finally:
        manager.unload()
        _reset_plugin_managers_for_tests()


@pytest.fixture
def db(tmp_path):
    from hermes_state import SessionDB
    db = SessionDB(Path(tmp_path) / "state.db")
    db.create_session(SID, "matrix")
    for role, text in (("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d")):
        db.append_message(SID, role, text)
    yield db
    db.close()


@pytest.fixture
def make_agent(db):
    from run_agent import AIAgent
    agents = []

    def make(api_mode=MODE):
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=api_mode, model="m1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], session_db=db,
                        session_id=SID)
        agent._spawn_background_review = lambda **kw: None
        agent.compression_checkpoint_required = False
        agent.warnings = []
        agent._emit_warning = agent.warnings.append
        agent.context_compressor._record_compression_failure_cooldown = lambda *a, **k: None
        agents.append(agent)
        return agent

    yield make
    for agent in agents:
        agent.close()


def _host(agent, build=None):
    from gateway.slash_commands import GatewaySlashCommandsMixin

    class Host(GatewaySlashCommandsMixin):
        pass

    host = Host()
    host._agent_cache = {KEY: (agent, 0.0)} if agent is not None else {}
    host._agent_cache_lock, host._running_agents, host.cleaned, host.adapters = None, {}, [], {}
    host._session_key_for_source = lambda source: source.key
    host._resolve_session_agent_runtime = lambda **kw: ("m1", {"api_mode": MODE, "api_key": "stub"})
    host._resolve_session_reasoning_config = lambda **kw: None

    async def in_executor(fn):
        return await asyncio.get_running_loop().run_in_executor(None, fn)

    async def build_agent(session_id, model, runtime_kwargs):
        return build()

    async def cleanup(agent, **kw):  # the worker has returned from compact_native_now when cleanup starts
        host.cleaned.append((agent, getattr(agent, "_manual_native_compaction", "unset")))

    async def no_owner_turn(key):
        pass

    async def session_for(source):
        return SimpleNamespace(session_key=source.key, session_id=SID)
    host._run_in_executor_with_context = in_executor
    host._build_manual_compression_agent = build_agent
    host._cleanup_agent_resources_off_loop = cleanup
    host._hm_stop_owner_turn = no_owner_turn
    host.async_session_store = SimpleNamespace(get_or_create_session=session_for)
    host._same_chat_runs = lambda source, key: []
    host._sibling_thread_run_keys = host._chat_scoped_run_keys = lambda source, runs: []
    return host


def _compress(host):
    return host._run_manual_compression(SimpleNamespace(platform=None, key=KEY), SimpleNamespace(session_id=SID), ROWS,
                                        parse_compress_args(""))


def _stop(host, key=KEY):
    event = SimpleNamespace(source=SimpleNamespace(platform=None, key=key), accept_interrupt=lambda: None,
                            _stop_revoked_confirm_keys=set())
    return host._handle_stop_command(event)


async def _until(event):
    assert await asyncio.get_running_loop().run_in_executor(None, event.wait, 5)


@pytest.mark.parametrize("auto", ["native", "hermes", "off"])
def test_manual_compress_uses_the_runtimes_own_compactor_in_every_auto_mode(probe, db, make_agent, auto):
    _write_config(probe.home, {"auto": auto})
    agent = make_agent()
    rows = [m["content"] for m in db.get_messages(SID)]
    assert "Probe compacted this conversation" in asyncio.run(_compress(_host(agent)))
    assert probe.calls == [SID] and agent.context_compressor.compression_count == 1
    assert [m["content"] for m in db.get_messages(SID)] == rows  # no Hermes summary, mirror unchanged


def test_configuration_the_runtime_cannot_honour_is_refused_not_replaced(probe, make_agent):
    agent = make_agent()  # warm agent built under the earlier, valid configuration
    _write_config(probe.home, {"auto": "native", "threshold_tokens": 5000})
    reply = asyncio.run(_compress(_host(agent)))
    assert "Not compacted" in reply and "invalid for Probe" in reply and ">= 100000" in reply, reply
    assert probe.calls == [] and agent.context_compressor.compression_count == 0


def test_agent_on_another_route_is_refused_without_running_another_compactor(probe, make_agent):
    agent = make_agent("chat_completions")  # e.g. a fallback route still cached for the conversation
    attempted = []
    agent._compress_context = lambda *a, **kw: attempted.append(kw)
    reply = asyncio.run(_compress(_host(agent)))
    assert "couldn't compact" in reply and "currently on" in reply, reply
    assert attempted == [] and probe.calls == [] and agent.context_compressor.compression_count == 0


def test_a_failure_is_reported_once_by_the_reply_and_other_callers_keep_their_warning(probe, make_agent):
    probe.state["error"] = "Selected model is at capacity."
    agent = make_agent()
    reply = asyncio.run(_compress(_host(agent)))
    assert "couldn't compact" in reply and reply.count("Selected model is at capacity.") == 1
    assert agent.warnings == []  # the /compress reply is the one message

    # In-process /compress (CLI/TUI) and automatic attempts render no native outcome: the warning is their only error.
    compress_now(agent, ROWS, parse_compress_args(""))
    agent._compress_context(ROWS, "sys", approx_tokens=100)
    assert agent.warnings == ["⚠ Probe compaction failed: Selected model is at capacity."] * 2
    assert len(probe.calls) == 3 and agent.context_compressor.compression_count == 0


def test_stop_reaches_the_running_compaction_and_leaves_the_conversation_usable(probe, make_agent):
    probe.state["block"] = True
    agent = make_agent()
    host = _host(agent)

    async def compress_then_stop():
        task = asyncio.ensure_future(_compress(host))
        await _until(probe.state["running"])
        assert await _stop(host, OTHER_KEY) == t("gateway.stop.no_active")  # another conversation's stop: untouched
        assert not task.done()
        return await _stop(host), await asyncio.wait_for(task, 5)

    stopped, reply = asyncio.run(compress_then_stop())
    assert stopped == t("gateway.stop.stopped")
    assert "couldn't compact" in reply and agent.warnings == []  # the outcome, once
    assert probe.calls == [SID] and agent.context_compressor.compression_count == 0
    assert not agent._interrupt_requested and agent._manual_native_compaction is None

    # Nothing carries over: the next /stop has nothing to stop and the next compaction runs normally.
    probe.state.update(block=False, running=threading.Event())
    assert asyncio.run(_stop(host)) == t("gateway.stop.no_active")
    assert "Probe compacted" in asyncio.run(_compress(host))


def test_a_cancelled_compress_stops_the_native_call_and_cleans_up_after_it(probe, make_agent):
    """The adapter cancels the /compress task after a /stop or /new reply: the temporary agent is torn down only once
    the worker let go of it."""
    probe.state["block"] = True
    temporary = make_agent()
    host = _host(None, build=lambda: temporary)

    async def compress_then_cancel():
        task = asyncio.ensure_future(_compress(host))
        await _until(probe.state["running"])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(compress_then_cancel())
    assert probe.calls == [SID] and temporary.context_compressor.compression_count == 0
    assert host.cleaned == [(temporary, None)] and host._manual_native_compactions == {}
