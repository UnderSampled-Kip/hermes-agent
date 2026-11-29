"""Runtime registration through the real plugin loader and the ProviderRegistry lease path: scope, aliases,
reload/unload restoration, retained-generation cleanup and fail-closed selection. The fixture runtime is a synthetic
plugin; its "session" is an in-process generation-tagged value (no Codex/Claude process or provider)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest


class _InTreeRuntime:
    """Stands in for an in-tree (unscoped) external runtime registration; Hermes ships none since its native
    runtimes became plugins. Registered through ``register_runtime`` like a built-in, removed afterwards."""

    @staticmethod
    def build():
        from agent.agent_runtime import AgentRuntime

        class InTree(AgentRuntime):
            name = api_mode = "in_tree_rt"
            session_attr = "_in_tree_session"

            def eligible(self, provider, requested_provider=""):
                return provider in {"openai", "openai-codex"}
        return InTree()


@pytest.fixture
def builtin():
    from agent import agent_runtime
    runtime = _InTreeRuntime.build()
    agent_runtime.register_runtime(runtime)
    try:
        yield runtime
    finally:
        agent_runtime._runtime_registry.restore_registration(runtime.name, runtime, None)


def _plugin(
    home: Path, stamp: str, *, runtime_name: str = "runtime_probe",
    runtime_mode: str = "runtime_probe_mode", session_attr: str = "_probe_session", eligible: str = "True",
    retain: bool = False,
) -> None:
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "runtime-probe", "version": "0.1.0", "description": "runtime registrar fixture",
    }))
    (root / "__init__.py").write_text(
        "from agent.native_runtime_host import NativeHost, NativeRuntime\n"
        "from agent.runtime_turn_result import turn_result\n"
        f"STAMP = {stamp!r}\n"
        "class Session:\n"
        "    def __init__(self, jobs=()):\n"
        "        self.generation, self.jobs, self.log, self.turns, self.is_closed = STAMP, tuple(jobs), [], [], False\n"
        "    def pending_work(self):\n"
        "        self.log.append((self.generation, 'pending'))\n"
        "        return self.jobs\n"
        "    def close(self):\n"
        "        self.log.append((self.generation, 'close'))\n"
        "        self.is_closed = True\n"
        "class Probe(NativeRuntime):\n"
        f"    name = {runtime_name!r}\n"
        f"    api_mode = {runtime_mode!r}\n"
        f"    session_attr = {session_attr!r}\n"
        f"    retain_idle_session = {retain!r}\n"
        f"    def eligible(self, provider, requested_provider=''): return {eligible}\n"
        "    def run_native_turn(self, host, *, messages, **turn):\n"
        "        assert type(host) is NativeHost\n"
        "        session = host.session\n"
        "        if session is None: session = host.session = Session()\n"
        "        assert session.generation == STAMP, (session.generation, STAMP)\n"
        "        session.turns.append(STAMP)\n"
        "        messages.append({'role': 'assistant', 'content': 'ran ' + STAMP})\n"
        "        return turn_result((False, None), messages, api_calls=1, completed=True, error=None,\n"
        "                           final_response='ran ' + STAMP, agent_persisted=True)\n"
        "    def stamp(self): return STAMP\n"
        "def register(ctx):\n"
        "    ctx.register_runtime_provider(Probe())\n"
    )
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n")


def _session(runtime, jobs=()):
    """A native session as ``runtime``'s generation creates it (its plugin module's generation-tagged ``Session``)."""
    import sys
    return sys.modules[type(runtime).__module__].Session(jobs)


def _agent(api_mode: str):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=api_mode, model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    agent.api_mode = api_mode  # construction canonicalizes provider api_modes; model the stamped selection
    return agent


def test_real_plugin_discovery_reload_unload_and_profile_scope(tmp_path, monkeypatch):
    from agent.agent_runtime import close_runtime_sessions, get_runtime, runtime_names
    from hermes_cli.plugins import PluginManager

    home_a, home_b = tmp_path / "profile-a", tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()
    _plugin(home_a, "v1")
    _plugin(home_b, "b-only", runtime_mode="runtime_probe_mode")  # same name and alias, other profile
    manager_a, manager_b = PluginManager(scope_key=str(home_a)), PluginManager(scope_key=str(home_b))
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    manager_a.discover_and_load()
    try:
        assert manager_a._plugins["runtime-probe"].enabled
        assert get_runtime("runtime_probe").stamp() == "v1"
        assert get_runtime("runtime_probe_mode").stamp() == "v1", "api_mode alias resolves to the same runtime"
        assert "runtime_probe" in runtime_names()
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        assert get_runtime("runtime_probe") is None and get_runtime("runtime_probe_mode") is None
        manager_b.discover_and_load()  # profile B registers the same name/alias in its own scope: no collision
        assert get_runtime("runtime_probe_mode").stamp() == "b-only"
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        assert get_runtime("runtime_probe_mode").stamp() == "v1"

        _plugin(home_a, "v2-reloaded")
        manager_a.discover_and_load(force=True)
        assert manager_a._plugins["runtime-probe"].enabled
        owner = get_runtime("runtime_probe")
        assert owner.stamp() == "v2-reloaded" and get_runtime("runtime_probe_mode") is owner
        session = _session(owner)
        agent = SimpleNamespace(api_mode="runtime_probe_mode", _probe_session=session, _agent_runtime_ref=owner)
        manager_a.unload()
        assert get_runtime("runtime_probe") is None and get_runtime("runtime_probe_mode") is None
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        assert get_runtime("runtime_probe").stamp() == "b-only", "A's unload leaves B's registration"
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        close_runtime_sessions(agent)  # idle cleanup still reaches the creating generation after registry removal
        assert session.log == [("v2-reloaded", "close")] and agent._probe_session is None
    finally:
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        manager_b.unload()
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        manager_a.unload()


def test_scoped_plugin_unload_restores_the_displaced_builtin(tmp_path, monkeypatch, builtin):
    from agent.agent_runtime import get_runtime
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    assert get_runtime("in_tree_rt") is builtin
    _plugin(home, "shadow", runtime_name="in_tree_rt", runtime_mode="in_tree_rt", session_attr="_in_tree_session")
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager.discover_and_load()
    try:
        assert get_runtime("in_tree_rt").stamp() == "shadow"  # this profile only
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))
        assert get_runtime("in_tree_rt") is builtin
        monkeypatch.setenv("HERMES_HOME", str(home))
    finally:
        manager.unload()
    assert get_runtime("in_tree_rt") is builtin


def test_colliding_alias_from_another_runtime_is_refused_at_registration(tmp_path, monkeypatch, builtin):
    from agent.agent_runtime import get_runtime
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    _plugin(home, "thief", runtime_name="runtime_probe", runtime_mode="in_tree_rt")  # another runtime's api_mode
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager.discover_and_load()
    try:
        assert manager._plugins["runtime-probe"].error  # the plugin's load failed; nothing was registered
        assert get_runtime("runtime_probe") is None and get_runtime("in_tree_rt") is builtin
    finally:
        manager.unload()


def test_real_reload_keeps_existing_session_generation_for_switch(tmp_path, monkeypatch):
    from agent.agent_runtime import get_runtime, get_runtime_for_agent
    from agent.agent_runtime_helpers_switch import _retire_stale_runtime_sessions
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    _plugin(home, "v1")
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager.discover_and_load()
    v1 = get_runtime("runtime_probe")
    switch_session = _session(v1)
    switch_agent = SimpleNamespace(api_mode="runtime_probe_mode", _probe_session=switch_session, _agent_runtime_ref=v1)
    _plugin(home, "v2-reloaded")  # different length: same-size source in one second reuses the stale .pyc
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    assert v2 is not None and v2 is not v1 and v2.stamp() == "v2-reloaded"
    try:
        assert get_runtime_for_agent(SimpleNamespace(api_mode="runtime_probe_mode")) is v2
        assert get_runtime_for_agent(switch_agent, "runtime_probe") is v1
        assert get_runtime_for_agent(switch_agent, "runtime_probe_mode") is v1
        assert get_runtime_for_agent(switch_agent, "unrelated_mode") is None
        switch_agent.api_mode = "chat_completions"
        _retire_stale_runtime_sessions(switch_agent, "runtime_probe_mode")
        assert switch_session.log == [("v1", "close")] and switch_agent._probe_session is None
        assert not hasattr(switch_agent, "_agent_runtime_ref")
    finally:
        manager.unload()


def test_real_reload_keeps_owner_first_for_bulk_lifecycle_and_pending_work(tmp_path, monkeypatch, builtin):
    from agent.agent_runtime import (
        Release, close_runtime_sessions, get_runtime, pending_runtime_work, release_after_turn, runtimes_for_agent,
    )
    from hermes_cli.plugins import PluginManager

    home = tmp_path / "profile"
    home.mkdir()
    _plugin(home, "v1")
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager.discover_and_load()
    v1 = get_runtime("runtime_probe")

    def owned(*jobs):
        return SimpleNamespace(api_mode="runtime_probe_mode", _probe_session=_session(v1, jobs), _agent_runtime_ref=v1)

    release_agent, close_agent, pending_agent = owned(), owned(), owned("pending-v1")
    sessions = release_agent._probe_session, close_agent._probe_session, pending_agent._probe_session
    _plugin(home, "v2-reloaded", retain=True)  # v2 would RETAIN an idle session: only v1's policy releases it
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    assert v2 is not None and v2 is not v1
    try:
        runtime_slots = runtimes_for_agent(pending_agent)
        assert runtime_slots[0] is v1 and v2 not in runtime_slots
        assert builtin in runtime_slots, "unrelated external runtime remains enumerable"
        assert pending_runtime_work(pending_agent) == ("pending-v1",)
        assert sessions[2].log == [("v1", "pending")]
        assert release_after_turn(release_agent) == {"runtime_probe": Release.RELEASED}
        assert sessions[0].log == [("v1", "pending"), ("v1", "close")] and sessions[0].is_closed
        assert release_agent._probe_session is None
        assert not hasattr(release_agent, "_agent_runtime_ref")
        close_runtime_sessions(close_agent)
        assert sessions[1].log == [("v1", "close")] and close_agent._probe_session is None
        assert not hasattr(close_agent, "_agent_runtime_ref")
    finally:
        manager.unload()


def test_codex_named_plugin_dispatches_its_admitted_generation_through_real_dispatch(tmp_path, monkeypatch):
    """The Codex branch of dispatch runs exactly the generation dispatch admitted: a fresh agent reaches the reloaded
    plugin, and an agent still holding the old generation's session is refused, neither moved to v2 nor run on v1."""
    from agent.agent_runtime import Release, get_runtime, release_after_turn
    from hermes_cli.plugins import PluginManager
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home = tmp_path / "profile"
    home.mkdir()
    codex = dict(runtime_name="codex_app_server", runtime_mode="codex_app_server", session_attr="_codex_session")
    _plugin(home, "v1", **codex)
    manager = PluginManager(scope_key=str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager.discover_and_load()
    agents = []
    try:
        old = _agent("codex_app_server")
        agents.append(old)
        assert old.run_conversation("one")["final_response"] == "ran v1"
        old_session = old._codex_session
        _plugin(home, "v2-reloaded", **codex)
        manager.discover_and_load(force=True)
        v2 = get_runtime("codex_app_server")
        assert v2.stamp() == "v2-reloaded"
        fresh = _agent("codex_app_server")
        agents.append(fresh)
        assert fresh.run_conversation("one")["final_response"] == "ran v2-reloaded"
        with pytest.raises(RuntimeSelectionError, match="unloaded or replaced"):
            old.run_conversation("two")
        assert old_session.turns == ["v1"] and fresh._codex_session.turns == ["v2-reloaded"]
        assert release_after_turn(old) == {"codex_app_server": Release.RELEASED}
        assert old_session.is_closed and old_session.log[-1] == ("v1", "close")
        assert old.run_conversation("three")["final_response"] == "ran v2-reloaded"
    finally:
        for agent in agents:
            agent.close()
        manager.unload()


def test_runtime_registration_is_refused_by_host_plugin_context():
    from hermes_cli.plugin_host_child import RemotePluginContext
    from hermes_cli.plugin_host_wire import PluginHostUnsupported
    from hermes_cli.plugin_isolation import HOST_UNSUPPORTED_CTX_METHODS

    assert "cannot cross" in HOST_UNSUPPORTED_CTX_METHODS["register_runtime_provider"]
    ctx = RemotePluginContext(None, "runtime-probe", {"ctx_methods": ["register_runtime_provider"]})
    with pytest.raises(PluginHostUnsupported, match="register_runtime_provider"):
        ctx.register_runtime_provider(object())


def test_legacy_runtime_alias_fails_closed_when_registration_is_absent():
    """``model.openai_runtime: codex_app_server`` with no Codex runtime registered (its plugin not loaded)."""
    from agent import agent_runtime
    from hermes_cli.runtime_provider import RuntimeSelectionError, select_runtime

    assert agent_runtime.get_runtime("codex_app_server") is None
    with pytest.raises(RuntimeSelectionError, match="unavailable runtime 'codex_app_server'"):
        select_runtime(provider="openai", api_mode="codex_responses", model_cfg={"openai_runtime": "codex_app_server"})


def test_legacy_runtime_alias_rejects_ineligible_registered_runtime(builtin):
    from hermes_cli.runtime_provider import RuntimeSelectionError, select_runtime

    with pytest.raises(RuntimeSelectionError, match="cannot serve provider 'anthropic'"):
        select_runtime(provider="anthropic", api_mode="anthropic_messages", model_cfg={"openai_runtime": "in_tree_rt"})


def test_legacy_and_explicit_selection_of_a_plugin_runtime_follow_its_registration(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginManager
    from hermes_cli.runtime_provider import RuntimeSelectionError, select_runtime

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    legacy = {"openai_runtime": "runtime_probe"}
    with pytest.raises(RuntimeSelectionError, match="unavailable runtime 'runtime_probe'"):
        select_runtime(provider="openai", api_mode="chat_completions", model_cfg=legacy)
    with pytest.raises(RuntimeSelectionError, match="unknown runtime 'runtime_probe'"):
        select_runtime(provider="openai", api_mode="chat_completions", explicit="runtime_probe")
    _plugin(home, "v1", eligible="provider == 'openai'")
    manager = PluginManager(scope_key=str(home))
    manager.discover_and_load()
    try:
        assert select_runtime(provider="openai", api_mode="chat_completions", model_cfg=legacy) == "runtime_probe_mode"
        assert select_runtime(provider="openai", api_mode="chat_completions",
                              explicit="RUNTIME_PROBE") == "runtime_probe_mode"
        with pytest.raises(RuntimeSelectionError, match="cannot serve provider 'xai'"):
            select_runtime(provider="xai", api_mode="codex_responses", model_cfg=legacy)
        with pytest.raises(RuntimeSelectionError, match="refusing to fall back"):
            select_runtime(provider="xai", api_mode="codex_responses", explicit="runtime_probe")
    finally:
        manager.unload()


def test_full_turn_dispatch_rejects_stamped_but_unregistered_runtime_mode(monkeypatch):
    from hermes_cli.runtime_provider import RuntimeSelectionError

    called = []
    monkeypatch.setattr("agent.hermes_runtime.run_turn",
                        lambda *args, **kw: called.append("hermes") or {"final_response": "wrong"})
    agent = _agent("removed_native_runtime_mode")
    try:
        with pytest.raises(RuntimeSelectionError, match="does not identify a registered runtime"):
            agent.run_conversation("dispatch must fail closed")
        assert called == []
    finally:
        agent.close()
