"""A manual native /compress reports its failure once, and the conversation's /stop reaches it.

Live finding (2026-10-29, Codex, Matrix): a failed manual /compress answered twice (the host's compaction warning and
the /compress reply), and a /stop sent while it ran (between turns, so no running agent) answered "nothing to stop"
while the compaction went on. Real AIAgent + SessionDB + the gateway's /compress and /stop handlers + a plugin
``NativeRuntime`` loaded through the plugin manager whose operation waits until it is stopped; no network.
"""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

MODE = "probe_stop_runtime"
SID = "sess-native-stop"
KEY = "agent:main:matrix:dm:!room"
OTHER_KEY = "agent:main:matrix:dm:!other"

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


@pytest.fixture
def probe(tmp_path, monkeypatch):
    from agent.agent_runtime import get_runtime
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager
    home = tmp_path / "profile"
    root = home / "plugins" / "runtime-probe-stop"
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe-stop", "version": "0.1.0"}))
    (root / "__init__.py").write_text(_PLUGIN)
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["runtime-probe-stop"]}, "compression": {"auto": "hermes"}}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    discover_plugins()
    manager = get_plugin_manager()
    try:
        runtime = get_runtime(MODE)
        module = sys.modules[type(runtime).__module__]
        module.STATE.update(error=None, block=False, running=threading.Event())
        yield SimpleNamespace(calls=module.CALLS, state=module.STATE)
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


def _agent(db):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=MODE, model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], session_db=db,
                    session_id=SID)
    agent._spawn_background_review = lambda **kw: None
    agent.compression_checkpoint_required = False
    agent.warnings = []
    agent._emit_warning = agent.warnings.append
    agent.context_compressor._record_compression_failure_cooldown = lambda *a, **k: None
    return agent


def _host(agent, build=None):
    from gateway.slash_commands import GatewaySlashCommandsMixin

    class Host(GatewaySlashCommandsMixin):
        pass

    host = Host()
    host._agent_cache = {KEY: (agent, 0.0)} if agent is not None else {}
    host._agent_cache_lock, host._running_agents, host.cleaned, host.adapters = None, {}, [], {}
    host._session_key_for_source = lambda source: source.key
    host._resolve_session_agent_runtime = lambda **kw: ("m1", {"api_mode": MODE, "api_key": "stub"})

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
    from agent.conversation_compression_manual import parse_compress_args
    return host._run_manual_compression(
        SimpleNamespace(platform=None, key=KEY), SimpleNamespace(session_id=SID), [{"role": "user", "content": "x"}] * 4,
        parse_compress_args(""))


def _stop(host, key=KEY):
    return host._handle_stop_command(SimpleNamespace(source=SimpleNamespace(platform=None, key=key)))


async def _until(event):
    assert await asyncio.get_running_loop().run_in_executor(None, event.wait, 5)


def test_manual_failure_is_reported_once_by_the_reply_and_other_callers_keep_their_warning(probe, db):
    from agent.conversation_compression_manual import compress_now, parse_compress_args
    probe.state["error"] = "Selected model is at capacity."
    agent = _agent(db)
    try:
        reply = asyncio.run(_compress(_host(agent)))
        assert "couldn't compact" in reply and reply.count("Selected model is at capacity.") == 1
        assert agent.warnings == []  # the /compress reply is the one message
        assert agent.context_compressor.compression_count == 0

        # In-process /compress (CLI/TUI) renders no native outcome: the host's warning stays its only error.
        compress_now(agent, [{"role": "user", "content": "x"}] * 4, parse_compress_args(""))
        assert agent.warnings == ["⚠ Probe compaction failed: Selected model is at capacity."]
        # So does an automatic attempt.
        agent._compress_context([{"role": "user", "content": "x"}] * 4, "sys", approx_tokens=100)
        assert len(agent.warnings) == 2 and len(probe.calls) == 3
        assert agent.context_compressor.compression_count == 0
    finally:
        agent.close()


def test_stop_reaches_the_running_manual_compaction_and_leaves_the_conversation_usable(probe, db):
    from agent.i18n import t
    probe.state["block"] = True
    agent = _agent(db)
    host = _host(agent)

    async def scenario():
        task = asyncio.ensure_future(_compress(host))
        await _until(probe.state["running"])
        assert await _stop(host, OTHER_KEY) == t("gateway.stop.no_active")  # another conversation's stop: untouched
        assert not task.done()
        stopped = await _stop(host)
        return stopped, await asyncio.wait_for(task, 5)

    try:
        _check_stopped(probe, agent, host, *asyncio.run(scenario()))
    finally:
        agent.close()


def _check_stopped(probe, agent, host, stopped, reply):
    from agent.i18n import t
    assert stopped == t("gateway.stop.stopped")
    assert "couldn't compact" in reply and agent.warnings == []  # the outcome, once
    assert probe.calls == [SID] and agent.context_compressor.compression_count == 0
    assert not agent._interrupt_requested and host._manual_native_compactions == {}
    assert agent._manual_native_compaction is None

    # Afterwards a /stop has nothing to stop, and the next compaction runs normally (no stop carried over).
    probe.state.update(block=False, running=threading.Event())
    assert asyncio.run(_stop(host)) == t("gateway.stop.no_active")
    assert "Probe compacted" in asyncio.run(_compress(host))
    assert agent.context_compressor.compression_count == 1


def test_a_stop_before_the_native_call_attempts_nothing(probe, db):
    from agent.conversation_compression_native import compact_native_now
    from agent.native_runtime_host import ManualNativeCompaction
    agent = _agent(db)
    try:
        manual = ManualNativeCompaction()
        manual.stop()
        outcome = compact_native_now(agent, task_id=SID, runtime_name=MODE, manual=manual)
        assert (outcome.status, outcome.failure_class) == ("aborted", "commit_fence_cancelled")
        assert probe.calls == [] and agent.warnings == [] and agent.context_compressor.compression_count == 0
    finally:
        agent.close()


def test_a_cancelled_compress_stops_the_native_call_and_cleans_up_after_it(probe, db):
    """The adapter cancels the /compress task after a /stop or /new reply: the native call is stopped too, and the
    temporary agent is torn down only once the worker let go of it."""
    probe.state["block"] = True
    temporary = _agent(db)
    host = _host(None, build=lambda: temporary)

    async def scenario():
        task = asyncio.ensure_future(_compress(host))
        await _until(probe.state["running"])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    assert probe.calls == [SID] and temporary.context_compressor.compression_count == 0
    assert host.cleaned == [(temporary, None)] and host._manual_native_compactions == {}
    temporary.close()
