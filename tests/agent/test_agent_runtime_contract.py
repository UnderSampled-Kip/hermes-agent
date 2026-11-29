"""AgentRuntime contract: ordinary Hermes is the first implementation; Codex/Claude (and plugin runtimes) register against
the same seam, and the host's per-vendor decisions (turn dispatch, interrupt slot, retire-on-switch, compaction, selection
names) read the registry rather than literal api_mode sets. Synthetic; no provider/native process."""
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr


def test_hermes_is_the_only_builtin_runtime_and_native_ones_are_plugins():
    assert "default" in nr.runtime_names()
    assert nr.get_runtime("default").api_mode == "" and not nr.is_external_api_mode("chat_completions")
    # Codex app-server and Claude Code are runtime plugins (their own suites), absent until one is loaded.
    assert nr.get_runtime("codex_app_server") is None and nr.get_runtime("claude_code") is None
    assert not nr.is_external_api_mode("codex_app_server")


def test_interrupt_slot_and_retire_follow_the_registry_not_vendor_literals(monkeypatch):
    from agent import interrupt_control as ic
    from agent.agent_runtime_helpers import _retire_stale_runtime_sessions
    calls = []

    class Plugin(nr.AgentRuntime):
        name = api_mode = "plugin_rt"
        session_attr = "_plugin_session"
        def eligible(self, provider, requested_provider=""): return True
        def close_session(self, agent): calls.append("closed")
    monkeypatch.setitem(nr._REGISTRY, "plugin_rt", Plugin())
    agent = SimpleNamespace(api_mode="plugin_rt", _plugin_session=SimpleNamespace(request_interrupt=lambda: "x"))
    assert ic._ic_runtime_session_method(agent, "request_interrupt")() == "x"
    _retire_stale_runtime_sessions(SimpleNamespace(api_mode="chat_completions"), "plugin_rt")
    assert calls == ["closed"]


def test_runtime_names_for_selection_come_from_the_registry(monkeypatch):
    from hermes_cli.runtime_provider import select_runtime
    class Plugin(nr.AgentRuntime):
        name = api_mode = "plugin_rt"
        def eligible(self, provider, requested_provider=""): return provider == "p"
    monkeypatch.setitem(nr._REGISTRY, "plugin_rt", Plugin())
    assert select_runtime(provider="p", api_mode="chat_completions", explicit="plugin_rt") == "plugin_rt"
    with pytest.raises(ValueError, match="refusing to fall back"):
        select_runtime(provider="q", api_mode="chat_completions", explicit="plugin_rt")
    with pytest.raises(ValueError, match="unknown runtime"):
        select_runtime(provider="p", api_mode="chat_completions", explicit="nope")


def test_runtime_without_native_compaction_is_refused_not_summarised():
    assert nr.get_runtime("default").compact(SimpleNamespace()) is None
