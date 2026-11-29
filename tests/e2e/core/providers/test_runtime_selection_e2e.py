"""Whole-turn runtime selection end to end in core: default Hermes, and a native runtime no loaded plugin provides
(Codex app-server and Claude Code are runtime plugins with their own end-to-end suites: plugins/codex-runtime/tests/
test_codex_e2e_runtime_selection.py, plugins/claude-code-runtime/tests/test_claude_e2e.py).

Real: ``config.yaml`` -> ``load_config`` -> ``resolve_runtime_provider`` -> ``AIAgent`` -> ``AgentRuntime`` dispatch ->
``SessionDB``. Fake: only ``FakeLLMServer`` (ordinary Hermes' provider). Fixture API keys are synthetic.
"""
from __future__ import annotations
import json
import sys
from typing import Any
import pytest
from types import SimpleNamespace
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh wrapper for the fake codex binary"),
    pytest.mark.live_system_guard_bypass,  # the fake codex app-server may outlive its client on a failed assertion
]

CODEX_MODEL = "gpt-5.5"

LEDGER = "ORCHID-LEDGER-LINE"


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """Nothing here may leave the machine: a synthetic key reaching a real endpoint is a test bug, not a skip."""
    import socket
    real_connect = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else ""
        if self.family in (socket.AF_INET, socket.AF_INET6) and host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"test attempted a non-loopback connection to {address!r}")
        return real_connect(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)


class Host:
    """Profile homes + the way a CLI/gateway turn is built: resolve the route from config, one fresh agent per turn."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.tmp, self.mp, self.dbs = tmp_path, monkeypatch, {}
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-synthetic-fixture")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-synthetic-fixture")
        self.codex = SimpleNamespace(bin=tmp_path / "codex" / "bin" / "codex")  # never spawned: no Codex plugin here
        (tmp_path / "ledger.txt").write_text(LEDGER + "\n", encoding="utf-8")
        self.read_args = {"path": str(tmp_path / "ledger.txt")}
        self.home = None

    def profile(self, name: str, config: str):
        home = self.tmp / "profiles" / name
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(config.replace("@CODEX@", str(self.codex.bin)) + NO_AUX, encoding="utf-8")
        return home

    def use(self, home):
        """Make ``home`` the process' active profile (what ``hermes -p`` / a gateway profile scope binds)."""
        from hermes_state import SessionDB
        self.mp.setenv("HERMES_HOME", str(home))
        self.home = home
        if home not in self.dbs:
            self.dbs[home] = SessionDB(db_path=home / "state.db")
        return self.dbs[home]

    def agent(self, session_id: str, *, provider: str | None = None, runtime: str | None = None, model: str | None = None,
              toolsets=("file",)):
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from run_agent import AIAgent
        model_cfg = load_config().get("model") or {}
        model = model or model_cfg.get("default") or ""
        requested = provider or model_cfg.get("provider")
        route = resolve_runtime_provider(requested=requested, target_model=model, runtime_selection=runtime)
        agent = AIAgent(
            model=model, provider=route["provider"], requested_provider=requested,
            api_key=route["api_key"], base_url=route["base_url"], api_mode=route["api_mode"],
            session_id=session_id, session_db=self.dbs[self.home], platform="cli", quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=list(toolsets))
        agent._spawn_background_review = lambda **kw: None
        return agent

    def turn(self, session_id: str, text: str, **route) -> dict[str, Any]:
        db = self.dbs[self.home]
        agent = self.agent(session_id, **route)
        try:
            return agent.run_conversation(text, conversation_history=db.get_messages_as_conversation(session_id))
        finally:
            agent.close()

    def rows(self, session_id: str) -> list[dict]:
        return self.dbs[self.home].get_messages_as_conversation(session_id)


@pytest.fixture
def host(tmp_path, monkeypatch):
    h = Host(tmp_path, monkeypatch)
    from tools.terminal_tool import set_approval_callback
    set_approval_callback(None)
    yield h
    set_approval_callback(None)
    for db in h.dbs.values():
        db.close()

NO_AUX = "auxiliary:\n  title_generation:\n    enabled: false\n"   # no side-LLM call may follow a turn

CODEX_PROFILE = f"model:\n  provider: openai\n  default: {CODEX_MODEL}\n  codex_bin: @CODEX@\nruntime:\n  agent: codex_app_server\n"


def test_config_selects_default_and_refuses_a_runtime_no_loaded_plugin_provides(host):
    """Unset selection is ordinary Hermes; a runtime whose plugin is not loaded for the profile (Codex app-server by
    ``runtime.agent`` or the deprecated ``model.openai_runtime``, Claude Code by request) is refused before any turn:
    never a silent fallback to Hermes."""
    from hermes_cli.runtime_provider import RuntimeSelectionError

    with FakeLLMServer([Text("PLAIN-REPLY")]) as llm:
        plain = host.profile("plain", "")
        write_hermes_home(plain, llm.base_url, extra_config=NO_AUX)
        host.use(plain)
        assert host.agent("s-plain").api_mode == "chat_completions"          # unset selection = ordinary Hermes
        assert host.turn("s-plain", "hello plain")["final_response"] == "PLAIN-REPLY"
        assert len(llm.main_requests()) == 1
        with pytest.raises(RuntimeSelectionError, match="claude_code"):          # plugin runtime not installed here
            host.agent("s-plain-claude", runtime="claude_code")
        assert len(llm.main_requests()) == 1

    host.use(host.profile("codex", CODEX_PROFILE))
    with pytest.raises(RuntimeSelectionError, match="codex_app_server"):          # codex-runtime plugin absent
        host.agent("s-codex")
    legacy = CODEX_PROFILE.replace("runtime:\n  agent: codex_app_server\n", "").replace(
        "  codex_bin:", "  openai_runtime: codex_app_server\n  codex_bin:")
    host.use(host.profile("codex-legacy", legacy))
    with pytest.raises(RuntimeSelectionError, match="unavailable runtime 'codex_app_server'"):
        host.agent("s-codex-legacy")
