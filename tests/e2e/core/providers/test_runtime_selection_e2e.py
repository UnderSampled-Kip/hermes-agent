"""Whole-turn runtime selection end to end in core: default Hermes, and a native runtime no loaded plugin provides
(Codex app-server and Claude Code are runtime plugins with their own end-to-end suites: plugins/codex-runtime/tests/
test_codex_e2e_runtime_selection.py, plugins/claude-code-runtime/tests/test_claude_e2e.py).

Real: ``config.yaml`` -> ``load_config`` -> ``resolve_runtime_provider`` -> ``AIAgent`` -> ``AgentRuntime`` dispatch ->
``SessionDB``. Fake: only ``FakeLLMServer`` (ordinary Hermes' provider). Fixture API keys are synthetic.
"""
from __future__ import annotations

import json
import sys

import pytest

from tests._fixtures.native_e2e import LEDGER, NO_AUX, Host, hosted, loopback_only  # noqa: F401  (fixture)
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX sh wrapper for the fake codex binary"),
    pytest.mark.live_system_guard_bypass,  # the fake codex app-server may outlive its client on a failed assertion
]

CODEX_MODEL = "gpt-5.5"


@pytest.fixture
def host(tmp_path, monkeypatch):
    yield from hosted(Host(tmp_path, monkeypatch))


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
