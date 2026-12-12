"""An explicit runtime (``/model --runtime``) in the classic CLI, the TUI and ACP: it survives a restart/resume and any
switch whose route can run it, is dropped (and said so) by a provider change that cannot, and a derived runtime
(profile defaults, an owned provider) is never recorded as a choice. Synthetic runtimes and credential rungs; the switch
pipeline is the real ``switch_model``."""
import json
import threading
import types

import pytest

import cli  # noqa: F401  (loads the CLI config at import, before ``world`` patches it)

from agent import agent_runtime as nr
from hermes_cli import model_switch, runtime_provider as rp


class _Native(nr.AgentRuntime):
    def __init__(self, name, spellings):
        self.name = self.api_mode = name
        self.spellings, self.forward_api_modes, self.forward_credentials = spellings, ("chat_completions",), ("api_key",)

    def eligible(self, provider, requested_provider=""):
        return False


@pytest.fixture(autouse=True)
def world(monkeypatch):
    monkeypatch.setitem(nr._REGISTRY, "claude_code", _Native("claude_code", ("claude-code",)))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Native("codex_app_server", ("codex",)))
    cfg = {"model": {"provider": "openrouter", "default": "m"}, "runtime": {"provider_defaults": {"zai": "codex_app_server"}}}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr(rp, "_ladder_rungs", lambda requested, key, url, model: [{
        "provider": requested, "api_mode": "chat_completions", "api_key": key or "synthetic-key",
        "base_url": url or "https://synthetic.invalid/v1", "source": "test"}])
    monkeypatch.setattr(model_switch, "_validate_switch", lambda st: None)
    return cfg


# ---------------------------------------------------------------- classic CLI

def _cli():
    patches = []
    db = types.SimpleNamespace(update_session_model=lambda *a: None,
                               patch_session_model_config=lambda sid, patch: patches.append(patch))
    cli = types.SimpleNamespace(
        agent=None, _gateway_session_open=False, provider="openrouter", requested_provider="openrouter", model="m",
        base_url="", api_key="k", api_mode="", _explicit_api_key=None, _explicit_base_url=None, _explicit_runtime="",
        reasoning_config=None, _session_db=db, session_id="sid", _confirmed_switch_warning=None,
        _model_switch_one_turn=False, _console_print=lambda *a, **k: None)
    return cli, patches


def _cli_pick(cli, patches, target, provider="", runtime=""):
    import hermes_cli.cli_model_switch_mixin as mixin
    mixin._resolve_cli_reasoning = lambda c: None
    result = mixin._switch_model_from(cli, target, is_global=False, explicit_provider=provider,
                                      user_providers=None, custom_providers=None, runtime=runtime)
    assert result.success, result.error_message
    assert mixin.CLIModelSwitchMixin._stage_and_swap_model(cli, result, cli.model) is True
    mixin.CLIModelSwitchMixin._persist_model_switch_to_session(cli, result)
    return result


def test_classic_cli_keeps_an_explicit_runtime_across_picks_and_restart_and_drops_it_where_the_provider_cannot_run_it(monkeypatch):
    import hermes_cli.cli_model_switch_mixin as mixin
    cli, patches = _cli()
    r = _cli_pick(cli, patches, "claude-x", "anthropic", "claude-code")   # a spelling; stored canonically
    assert r.runtime == "claude_code" and cli._explicit_runtime == "claude_code" and cli.api_mode == "claude_code"
    assert patches[-1]["gateway_runtime"]["runtime"] == "claude_code" and patches[-1]["runtime"] == "claude_code"
    assert "synthetic-key" not in json.dumps(patches[-1])

    r2 = _cli_pick(cli, patches, "claude-y")                               # model-only pick: the runtime rides along
    assert r2.runtime == "claude_code" and cli._explicit_runtime == "claude_code"

    # a restart / --resume: the stored route brings the explicit runtime back; a fresh CLI refreshes under it
    row = {"model": "claude-y", "model_config": json.dumps(patches[-1])}
    resumed, _ = _cli()
    mixin._resolve_cli_reasoning = lambda c: None
    mixin.CLIModelSwitchMixin._restore_session_model(resumed, row, quiet=True)
    assert resumed._explicit_runtime == "claude_code" and resumed.provider == "anthropic"
    assert rp.resolve_runtime_provider(requested="anthropic", runtime_selection=resumed._explicit_runtime)["api_mode"] == "claude_code"

    r3 = _cli_pick(cli, patches, "glm-x", "deepseek")                      # another provider that can run it: kept
    assert r3.runtime == "claude_code" and cli._explicit_runtime == "claude_code"
    monkeypatch.setattr(nr._REGISTRY["claude_code"], "forward_api_modes", ("anthropic_messages",))
    r4 = _cli_pick(cli, patches, "glm-y", "openrouter")                           # one that cannot: lands without it, says so
    assert r4.runtime == "" and cli._explicit_runtime == "" and patches[-1]["runtime"] is None
    assert patches[-1]["gateway_runtime"]["runtime"] is None and "was not kept" in r4.warning_message

    # an older session row (no runtime field) resumes unchanged
    legacy, _ = _cli()
    legacy._explicit_runtime = "stale"
    mixin.CLIModelSwitchMixin._restore_session_model(legacy, {"model": "claude-y", "model_config": json.dumps(
        {"gateway_runtime": {"provider": "anthropic", "base_url": None, "api_mode": None}})}, quiet=True)
    assert legacy._explicit_runtime == "" and legacy.provider == "anthropic"


def test_classic_cli_never_records_a_derived_runtime_as_a_choice(world):
    cli, patches = _cli()
    r = _cli_pick(cli, patches, "glm-x", "zai")                            # profile provider_defaults derive codex
    assert r.api_mode == "codex_app_server" and r.runtime == ""            # derived: not reported as explicit
    assert cli._explicit_runtime == "" and patches[-1]["runtime"] is None


def test_classic_cli_over_a_launch_policy_refuses_runtime_instead_of_dropping_it(monkeypatch):
    import cli as cli_mod
    from hermes_cli.cli_model_switch_mixin import CLIModelSwitchMixin
    out, toggled = [], []
    monkeypatch.setattr(cli_mod, "_cprint", lambda text="": out.append(text))
    stub = types.SimpleNamespace(_gateway_session_open=True, _explicit_runtime="", model="m", provider="p", requested_provider="p",
                                 _model_switch_one_turn=False, _model_command_context=lambda *a, **k: None,
                                 config={}, agent=None, _handle_codex_runtime=toggled.append)
    # Every session form: a runtime only a plugin registers, a toggle word with --session, a model beside it.
    for typed in ("/model --runtime claude-code", "/model --runtime codex --session", "/model --session --runtime hermes",
                  "/model m --runtime codex", "/model --runtime auto --session"):
        out.clear()
        CLIModelSwitchMixin._handle_model_switch(stub, typed)
        assert any("--runtime" in line and "launch policy" in line for line in out), (typed, out)
    assert toggled == []
    out.clear()
    CLIModelSwitchMixin._handle_model_switch(stub, "/model --runtime codex")              # bare: this session's too
    assert any("--runtime" in line and "launch policy" in line for line in out), out
    # Only an explicit --global is the profile's Codex toggle (a config write), not this session's runtime.
    CLIModelSwitchMixin._handle_model_switch(stub, "/model --runtime codex --global")
    assert toggled == ["/model codex"]


# ---------------------------------------------------------------- TUI

@pytest.fixture
def server(monkeypatch):
    import tui_gateway.server as srv
    for name in ("_restart_slash_worker", "_persist_live_session_system_prompt", "_append_model_switch_marker",
                 "_emit_session_info", "_merge_preflight_warning"):
        monkeypatch.setattr(srv, name, lambda *a, **k: None)
    monkeypatch.setattr(srv, "_expensive_model_confirm", lambda *a, **k: None)
    monkeypatch.setattr(srv, "_persist_live_session_runtime", lambda session: None)
    return srv


def _tui_agent():
    calls = []
    agent = types.SimpleNamespace(provider="openrouter", model="m", base_url="https://x.invalid/v1", api_key="k",
                                  api_mode="chat_completions", calls=calls, requested_provider="openrouter",
                                  reasoning_config=None, service_tier=None)

    def switch(**kw):
        calls.append(kw)
        agent.model, agent.provider, agent.api_mode = kw["new_model"], kw["new_provider"], kw["api_mode"]
    agent.switch_model = switch
    return agent


def test_tui_keeps_an_explicit_runtime_across_picks_and_rebuilds_and_drops_it_where_the_provider_cannot_run_it(server, monkeypatch):
    agent, session = _tui_agent(), {}
    session["agent"] = agent
    server._apply_model_switch("sid", session, "claude-x --provider anthropic --runtime codex", count_switch=False)
    assert agent.calls[-1]["api_mode"] == "codex_app_server" and agent._explicit_runtime == "codex_app_server"
    assert session["model_override"]["runtime"] == "codex_app_server"
    row = server._runtime_model_config(agent)
    assert row["runtime"] == "codex_app_server" and "api_key" not in json.dumps(row)

    server._apply_model_switch("sid", session, "claude-y", count_switch=False)      # model-only: kept
    assert agent.calls[-1]["api_mode"] == "codex_app_server" and agent._explicit_runtime == "codex_app_server"

    # resume/rebuild from the stored row: the explicit runtime keeps its top slot, whatever config derives
    stored = server._stored_session_runtime_overrides({"model": "claude-y", "model_config": json.dumps(row)})
    assert stored["model_override"]["runtime"] == "codex_app_server"
    _, runtime = server._resolve_agent_model_runtime(
        {**stored["model_override"], "api_mode": None}, stored["provider_override"])
    assert (runtime["provider"], runtime["api_mode"]) == ("anthropic", "codex_app_server")

    server._apply_model_switch("sid", session, "glm-x --provider deepseek", count_switch=False)   # it can run it: kept
    assert agent._explicit_runtime == "codex_app_server" and session["model_override"]["runtime"] == "codex_app_server"
    monkeypatch.setattr(nr._REGISTRY["codex_app_server"], "forward_api_modes", ("codex_responses",))
    out = server._apply_model_switch("sid", session, "glm-y --provider openrouter", count_switch=False)  # it cannot: dropped
    assert agent._explicit_runtime == "" and "runtime" not in session["model_override"] and "was not kept" in out["warning"]
    assert "runtime" not in server._runtime_model_config(agent)


def test_tui_row_without_a_runtime_resumes_unchanged_and_derived_runtimes_are_not_stored(server, world):
    plain = server._stored_session_runtime_overrides({"model": "m", "model_config": json.dumps({"provider": "anthropic"})})
    assert "runtime" not in plain["model_override"]
    agent, session = _tui_agent(), {}
    session["agent"] = agent
    server._apply_model_switch("sid", session, "glm-x --provider zai", count_switch=False)      # derived (provider_defaults)
    assert agent.calls[-1]["api_mode"] == "codex_app_server" and agent._explicit_runtime == ""
    assert "runtime" not in server._runtime_model_config(agent) and "runtime" not in session["model_override"]


# ---------------------------------------------------------------- ACP

def test_acp_slash_model_takes_runtime_keeps_it_and_clears_it_on_a_provider_change():
    pytest.importorskip("acp")
    from acp_adapter.server import HermesACPAgent
    built = []

    class _SM:
        def _make_agent(self, **kw):
            rt = rp.resolve_runtime_provider(requested=kw["requested_provider"], target_model=kw["model"],
                                             runtime_selection=kw.get("runtime_selection"))
            built.append((kw["requested_provider"], kw.get("runtime_selection"), rt["api_mode"]))
            return types.SimpleNamespace(provider=rt["provider"], model=kw["model"], api_mode=rt["api_mode"],
                                         base_url=rt["base_url"], api_key="k",
                                         _explicit_runtime=str(kw.get("runtime_selection") or ""))

        def save_session(self, sid):
            pass
    agent = HermesACPAgent(session_manager=_SM())
    state = types.SimpleNamespace(session_id="s1", cwd=".", model="m", is_running=False, command_op=False, queued_prompts=[],
                                  runtime_lock=threading.Lock(),
                                  agent=types.SimpleNamespace(provider="openrouter", base_url="https://x.invalid/v1", api_key="k"))
    out = agent._cmd_model("claude-x --provider anthropic --runtime claude-code", state)
    assert "claude-x" in out and built[-1] == ("anthropic", "claude_code", "claude_code")
    assert state.agent._explicit_runtime == "claude_code"
    agent._cmd_model("claude-y", state)                                        # model-only pick: kept
    assert built[-1] == ("anthropic", "claude_code", "claude_code")
    agent._cmd_model("glm-x --provider deepseek", state)                       # provider change: cleared
    assert built[-1] == ("deepseek", None, "chat_completions") and state.agent._explicit_runtime == ""
    bad = agent._cmd_model("--runtime codex --global", state)                  # no runtime slot in --global: a message
    assert "--runtime" in bad


def test_acp_persists_the_explicit_runtime_only_and_restores_it():
    pytest.importorskip("acp")
    from acp_adapter.session import SessionManager
    manager = object.__new__(SessionManager)
    captured = {}

    class _DB:
        def get_session(self, sid):
            return None

        def create_session(self, **kw):
            captured.update(kw["model_config"])
    manager._get_db = lambda: _DB()
    state = types.SimpleNamespace(
        session_id="s1", model="m", cwd=".", history=[{"role": "user", "content": "hi"}],
        agent=types.SimpleNamespace(provider="anthropic", base_url="https://api.anthropic.com", api_mode="claude_code",
                                    _explicit_runtime="claude_code"))
    try:
        manager._persist(state)
    except Exception:
        pass
    assert captured.get("runtime") == "claude_code" and "api_key" not in captured
    state.agent._explicit_runtime = ""
    captured.clear()
    try:
        manager._persist(state)
    except Exception:
        pass
    assert "runtime" not in captured
