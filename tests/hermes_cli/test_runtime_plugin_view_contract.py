"""The supported plugin runtime contract is agent-free: ``ctx.register_runtime_provider`` accepts only a ``NativeRuntime``
that leaves every agent-taking ``AgentRuntime`` hook to the host, and every entry a plugin does implement receives a
view or a session-protocol call. Real PluginManager loads and real AIAgent dispatch; the fixture runtimes and their
"native sessions" are in-process fakes (no Codex/Claude process or provider). Not a sandbox test: plugin code is trusted
in-process Python."""
from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml
import pytest

MODE = "runtime_probe_mode"
# Each body defines ``runtime`` (the object the plugin registers); ``Base`` is the minimal valid NativeRuntime.
_PRELUDE = (
    "from agent.agent_runtime import AgentRuntime, HermesRuntime\n"
    "from agent.native_runtime_host import NativeRuntime\n"
    "class Base(NativeRuntime):\n"
    f"    name, api_mode = 'runtime_probe', {MODE!r}\n"
    "    def eligible(self, provider, requested_provider=''): return True\n"
)
_UNSUPPORTED = {
    "raw_agent_runtime": (
        "class Probe(AgentRuntime):\n"
        f"    name, api_mode = 'runtime_probe', {MODE!r}\n"
        "    def eligible(self, provider, requested_provider=''): return True\n"
        "    def run_turn(self, agent, **turn): raise AssertionError('raw agent reached')\n"
        "runtime = Probe()\n", "must subclass agent.native_runtime_host.NativeRuntime"),
    "in_tree_runtime_subclass": (
        "class Probe(HermesRuntime):\n"
        f"    name = api_mode = 'runtime_probe'\n"
        "runtime = Probe()\n", "must subclass agent.native_runtime_host.NativeRuntime"),
    "overridden_turn_hook": (
        "class Probe(Base):\n"
        "    def run_turn(self, agent, **turn): raise AssertionError('raw agent reached')\n"
        "runtime = Probe()\n", "overrides host-owned agent hooks run_turn"),
    "inherited_lifecycle_hook": (
        "class Raw:\n"
        "    def close_session(self, agent): raise AssertionError('raw agent reached')\n"
        "class Probe(Raw, Base): pass\n"
        "runtime = Probe()\n", "overrides host-owned agent hooks close_session"),
    "instance_hook": (
        "runtime = Base()\n"
        "runtime.pending_work = lambda agent: ()\n", "overrides host-owned agent hooks pending_work"),
}
# The agent-taking hooks of the runtime contract: each one is the host's for a plugin.
_AGENT_HOOKS = ("admit_async_event", "close_session", "compact", "native_auto_compaction", "pending_work",
                "release_after_turn", "request_interrupt", "run_turn", "session")


def _write(home: Path, body: str) -> None:
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe", "version": "0.1.0"}))
    (root / "__init__.py").write_text(
        _PRELUDE + body + f"LOG = {str(home / 'cleanup.log')!r}\n"
        "def register(ctx):\n"
        "    ctx.on_unload(lambda: open(LOG, 'a').write('disposed\\n'))  # registered first: must not survive\n"
        "    ctx.register_runtime_provider(runtime)\n")
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n")


@pytest.mark.parametrize("variant", sorted(_UNSUPPORTED))
def test_unsupported_raw_plugin_runtime_fails_the_load_clearly_without_side_effects(tmp_path, monkeypatch, variant):
    from agent.agent_runtime import HermesRuntime, get_runtime, runtime_names
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    body, message = _UNSUPPORTED[variant]
    _write(home, body)
    monkeypatch.setenv("HERMES_HOME", str(home))
    before = runtime_names()
    manager = PluginManager(scope_key=str(home))
    manager.discover_and_load()
    try:
        loaded = manager._plugins["runtime-probe"]
        assert not loaded.enabled and message in loaded.error, loaded.error
        assert get_runtime("runtime_probe") is None and get_runtime(MODE) is None and runtime_names() == before
        assert type(get_runtime("default")) is HermesRuntime
        assert not [r for r in manager._registration_order if r.plugin_key == "runtime-probe"]
        assert (home / "cleanup.log").read_text() == "disposed\n"  # the earlier registration was disposed
    finally:
        manager.unload()


@pytest.mark.parametrize("hook", _AGENT_HOOKS)
def test_every_agent_taking_hook_override_is_refused_by_the_registrar(hook):
    from agent.agent_runtime import get_runtime, register_runtime_provider
    from agent.native_runtime_host import NativeRuntime

    probe = type("Probe", (NativeRuntime,), {
        "name": "runtime_probe", "api_mode": MODE, "eligible": lambda self, provider, requested_provider="": True,
        hook: lambda self, agent, *a, **kw: None,
    })
    with pytest.raises(ValueError, match=f"overrides host-owned agent hooks {hook};"):
        register_runtime_provider(probe(), scope="view-contract-scope")
    assert get_runtime("runtime_probe") is None


_VIEW_PLUGIN = '''
from types import SimpleNamespace
from agent.native_runtime_host import NativeHost, NativeRuntime
from agent.runtime_async_events import AsyncAdmission, AsyncOutcome
from agent.runtime_turn_result import turn_result
SEEN = []  # (entry point, positional/keyword argument types) for every call the host makes into this plugin
def seen(entry, *args):
    SEEN.append((entry, tuple(type(a).__name__ for a in args)))
class Session:
    is_closed = False
    def pending_work(self):
        seen('session.pending_work'); return ()
    def request_interrupt(self, *args):
        seen('session.request_interrupt', *args)
    def admit_async(self, event):
        seen('session.admit_async', event); return AsyncAdmission(AsyncOutcome.WOKEN)
    def close(self):
        seen('session.close'); self.is_closed = True
class Probe(NativeRuntime):
    name, api_mode, session_attr = 'runtime_probe', %r, '_probe_session'
    display_name = 'Probe'  # agent-free metadata and policy overrides stay supported
    def eligible(self, provider, requested_provider=''): return True
    def compaction_policy_error(self, policy): return None
    def native_compaction_limit(self, policy): return None, ''
    def run_native_turn(self, host, **turn):
        seen('run_native_turn', host, *turn.values())
        if host.session is None: host.session = Session()
        turn['messages'].append({'role': 'assistant', 'content': 'ran'})
        return turn_result((False, None), turn['messages'], api_calls=1, completed=True, error=None,
                           final_response='ran', agent_persisted=True)
    def compact_native(self, host, messages, task_id):
        seen('compact_native', host, messages, task_id)
        def operation():
            seen('compact_native.operation')
            return SimpleNamespace(error=None, interrupted=False, compacted=True, no_op_reason=None)
        return operation
def register(ctx):
    ctx.register_runtime_provider(Probe())
''' % MODE


def test_supported_entry_points_receive_only_views_through_real_dispatch(tmp_path, monkeypatch):
    import sys

    from agent.agent_runtime import Release, admit_async_event, get_runtime, pending_runtime_work, release_after_turn
    from agent.runtime_async_events import AsyncEvent, AsyncKind
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager
    from run_agent import AIAgent

    home = tmp_path / "profile"
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe", "version": "0.1.0"}))
    (root / "__init__.py").write_text(_VIEW_PLUGIN)
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    discover_plugins()
    manager = get_plugin_manager()
    agent = None
    try:
        runtime = get_runtime("runtime_probe")
        assert runtime is not None and runtime.display_name == "Probe"
        seen = sys.modules[type(runtime).__module__].SEEN
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=MODE, model="m1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
        agent._spawn_background_review = lambda **kw: None
        agent.api_mode = MODE
        assert agent.run_conversation("one")["final_response"] == "ran"
        agent.compression_checkpoint_required = False
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        assert agent._compress_context(list(history), "sys", force=True)[0] == history
        assert admit_async_event(agent, AsyncEvent(AsyncKind.PEER, "evt-1", source="hermes:peer", body="hi")).outcome.value == "woken"
        assert pending_runtime_work(agent) == ()
        agent.interrupt("stop")
        assert release_after_turn(agent) == {"runtime_probe": Release.RELEASED} and agent._probe_session is None
        entries = [entry for entry, _types in seen]
        assert entries[0] == "run_native_turn" and "compact_native" in entries and "compact_native.operation" in entries
        assert {"session.admit_async", "session.pending_work", "session.request_interrupt",
                "session.close"} <= set(entries), entries
        for entry, types in seen:
            assert "AIAgent" not in types, (entry, types)  # no entry point ever receives the agent
            if entry in {"run_native_turn", "compact_native"}:
                assert types[0] == "NativeHost", (entry, types)
    finally:
        if agent is not None:
            agent.close()
        manager.unload()
        _reset_plugin_managers_for_tests()
