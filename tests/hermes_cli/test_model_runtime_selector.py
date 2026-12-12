"""``/model`` takes provider, model and runtime as three choices: ``--runtime`` routes to a session choice or to the
profile's Codex toggle by one rule on every surface; a runtime's spellings are one runtime; ``hermes`` is a runtime and
``auto`` clears the choice; a runtime alone keeps the provider and model, and a route that cannot run it is refused with
the explicit routes that can, never a provider (billing) change. Synthetic runtimes and credential rungs; the registry,
parser and switch pipeline are the real ones."""
import asyncio
import contextlib
import types

import pytest

import cli  # noqa: F401  (loads the CLI config at import, before ``world`` patches it)

from agent import agent_runtime as nr
from hermes_cli import codex_runtime_switch as crs, model_switch, runtime_provider as rp


class _Native(nr.AgentRuntime):
    def __init__(self, name, spellings, forward=("chat_completions",)):
        self.name = self.api_mode = name
        self.spellings, self.forward_api_modes, self.forward_credentials = spellings, forward, ("api_key",)

    def eligible(self, provider, requested_provider=""):
        return False


@pytest.fixture(autouse=True)
def world(monkeypatch):
    import providers
    from providers.base import ProviderProfile
    providers.list_providers()  # discovery done before the registries are copied
    for name in ("_REGISTRY", "_ALIASES", "_SOURCES"):
        monkeypatch.setattr(providers, name, dict(getattr(providers, name)))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(ProviderProfile(
        name="codex_app_server", runtime="codex_app_server", aux_fallback_provider="openai-codex", display_name="Codex",
        api_mode="codex_responses", auth_type="external_process"))
    providers.register_provider(ProviderProfile(
        name="claude-code", runtime="claude_code", aux_fallback_provider="anthropic", display_name="Claude Code",
        api_mode="anthropic_messages", auth_type="external_process"))
    # The spellings the claude-code-runtime plugin declares (its ``claude`` spelling: a runtime name, not a provider).
    monkeypatch.setitem(nr._REGISTRY, "claude_code", _Native("claude_code", ("claude-code", "claude"), ("anthropic_messages",)))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Native("codex_app_server", ("codex",), ("codex_responses",)))
    cfg = {"model": {"provider": "openrouter", "default": "m"}, "runtime": {"provider_defaults": {"openai": "codex_app_server"}}}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    # ``openai`` resolves to the custom rung over the OpenAI host (its Responses wire), as a real API-key route does.
    wire = {"anthropic": "anthropic_messages", "custom": "codex_responses", "openai-codex": "codex_responses",
            "claude-code": "anthropic_messages", "codex_app_server": "codex_responses"}
    monkeypatch.setattr(rp, "_ladder_rungs", lambda requested, key, url, model: [{
        "provider": requested, "api_mode": wire.get(requested, "chat_completions"), "api_key": key or "synthetic-key",
        "base_url": url or "https://synthetic.invalid/v1", "source": "test"}])
    monkeypatch.setattr(model_switch, "_validate_switch", lambda st: None)
    return cfg


def _pick(runtime="", model="", provider="", *, current="openrouter", held=""):
    return model_switch.switch_model(raw_input=model, current_provider=current, current_model="m",
                                     explicit_provider=provider, runtime=runtime, current_runtime=held)


# ---------------------------------------------------------------- one routing rule, one parser

@pytest.mark.parametrize("args,toggle", [
    ("--runtime", ""), ("--runtime --global", ""),                       # the state, read-only
    ("--runtime codex --global", "codex"), ("--global --runtime codex_app_server", "codex_app_server"),
    ("--runtime auto --global", "auto"), ("--runtime hermes --global", "hermes"), ("--runtime off --global", "off"),
    ("--runtime bogus --global", "bogus"),                               # unknown: the toggle names its vocabulary
    ("--runtime claude-code --global", None),                            # no profile toggle: the parser refuses it
    # without --global, every runtime word is this session's choice: no name is special-cased
    ("--runtime codex", None), ("--runtime codex_app_server", None), ("--runtime auto", None), ("--runtime hermes", None),
    ("--runtime default", None), ("--runtime claude-code", None), ("--runtime claude_code", None), ("--runtime claude", None),
    ("--runtime codex --session", None), ("--session --runtime codex_app_server", None), ("--runtime bogus", None),
    ("gpt-x --runtime codex", None), ("--runtime codex gpt-x", None), ("--provider openai --runtime codex", None),
    ("gpt-x", None), ("", None)])
def test_one_rule_splits_the_profile_toggle_from_a_session_choice(args, toggle):
    assert crs.runtime_flag_args(args) == toggle


def test_aliases_never_differ_in_scope():
    for a, b in (("codex", "codex_app_server"), ("hermes", "default")):
        for form in ("--runtime {}", "--runtime {} --global", "--runtime {} --session", "x --runtime {}"):
            assert (crs.runtime_flag_args(form.format(a)) is None) == (crs.runtime_flag_args(form.format(b)) is None)


def test_a_runtime_alone_is_this_sessions_choice_whatever_the_persist_default():
    for typed in ("--runtime claude-code", "--runtime codex --session", "--session --runtime auto"):
        request = model_switch.parse_model_switch_args(typed)
        assert request.is_session and request.scope == "session" and not request.errors
        assert model_switch.resolve_persist_behavior(request.is_global, request.is_session) is False
    with_model = model_switch.parse_model_switch_args("claude-x --runtime claude-code")
    assert with_model.target == "claude-x" and with_model.runtime == "claude-code" and with_model.scope == "default"
    refused = model_switch.parse_model_switch_args("claude-x --runtime claude-code --global")
    assert refused.errors == (model_switch.MODEL_SWITCH_ERR_RUNTIME_WITH_GLOBAL,)


# ---------------------------------------------------------------- the switch pipeline

def test_spellings_of_one_runtime_are_one_runtime():
    assert _pick("codex", current="openai").runtime == _pick("codex_app_server", current="openai").runtime == "codex_app_server"
    assert _pick("hermes", current="openai").runtime == _pick("default", current="openai").runtime == "default"
    assert _pick("claude-code", current="anthropic").runtime == _pick("claude_code", current="anthropic").runtime == "claude_code"
    assert _pick("claude", current="anthropic").runtime == "claude_code"
    as_provider = _pick(model="claude-x", provider="claude", current="openrouter")   # a provider alias stays Anthropic's API
    assert as_provider.success and as_provider.target_provider == "anthropic" and as_provider.runtime == ""


def test_a_runtime_alone_keeps_provider_and_model():
    r = _pick("claude-code", current="anthropic")
    assert (r.success, r.new_model, r.target_provider, r.api_mode, r.runtime) == (True, "m", "anthropic", "claude_code", "claude_code")


def test_hermes_is_a_runtime_that_outranks_a_default_and_auto_clears_the_choice():
    derived = _pick(model="m", current="openai")                         # provider_defaults: openai -> codex
    assert derived.api_mode == "codex_app_server" and derived.runtime == ""
    hermes = _pick("hermes", current="openai", held="codex_app_server")
    assert hermes.success and hermes.api_mode == "codex_responses" and hermes.runtime == "default"
    cleared = _pick("auto", current="openai", held="default")            # the choice goes; config decides again
    assert cleared.success and cleared.runtime == "" and cleared.api_mode == "codex_app_server"
    assert (cleared.new_model, cleared.target_provider) == ("m", "openai")


def test_a_runtime_the_route_cannot_run_is_refused_with_explicit_routes_and_no_provider_change():
    codex = _pick("codex", current="openai-codex")                        # Hermes's ChatGPT login: Codex cannot take it
    assert not codex.success and "Hermes-held OAuth/device login" in codex.error_message
    assert "Nothing was changed" in codex.error_message
    assert "/model --runtime codex_app_server --provider codex_app_server  (its own login)" in codex.error_message
    assert "--provider openai " in codex.error_message                     # the configured pairing, an API key
    claude = _pick("claude-code", current="openai")
    assert not claude.success and "--provider claude-code  (its own login)" in claude.error_message
    assert "--provider anthropic  (the anthropic credential Hermes holds)" in claude.error_message
    hermes = _pick("hermes", current="claude-code")                       # an owned provider runs only its runtime
    assert not hermes.success and "--runtime hermes --provider anthropic" in hermes.error_message


def test_an_explicit_combination_that_cannot_run_is_refused_whole():
    for runtime, provider in (("hermes", "claude-code"), ("codex", "claude-code"), ("claude-code", "openai-codex")):
        r = _pick(runtime, "x", provider, current="anthropic", held="claude_code")
        assert not r.success and r.target_provider == "" and r.runtime == ""


def test_a_held_runtime_rides_along_where_it_can_run_and_is_dropped_out_loud_where_it_cannot():
    kept = _pick(model="claude-y", provider="claude-code", current="anthropic", held="claude_code")
    assert kept.success and kept.runtime == "claude_code" and kept.target_provider == "claude-code"
    back = _pick(model="claude-y", provider="anthropic", current="claude-code", held="claude_code")
    assert back.success and back.runtime == "claude_code" and back.target_provider == "anthropic"   # API, same runtime
    moved = _pick(model="gpt-y", provider="openai-codex", current="openai", held="codex_app_server")
    assert moved.success and moved.runtime == "" and moved.target_provider == "openai-codex"
    assert "runtime codex_app_server was not kept for provider openai-codex" in moved.warning_message
    assert "Use provider 'codex_app_server'" in moved.warning_message


# ---------------------------------------------------------------- surfaces

def test_classic_cli_routes_session_forms_to_the_selector_and_only_global_to_the_profile(monkeypatch):
    import cli as cli_mod
    from hermes_cli.cli_model_switch_mixin import CLIModelSwitchMixin
    import hermes_cli.cli_model_switch_mixin as mixin
    picks, toggles = [], []
    monkeypatch.setattr(cli_mod, "_cprint", lambda text="": None)
    monkeypatch.setattr(mixin, "_switch_model_from", lambda c, target, **kw: picks.append((target, kw["runtime"])) or
                        types.SimpleNamespace(success=False, error_message="stop"))
    stub = types.SimpleNamespace(_gateway_session_open=False, _explicit_runtime="", model="m", provider="openai",
                                 base_url="", config={}, agent=None, _handle_codex_runtime=toggles.append)
    for typed in ("/model --runtime claude-code", "/model --runtime codex", "/model --runtime codex_app_server --session",
                  "/model --runtime hermes", "/model --runtime auto", "/model x --runtime codex"):
        CLIModelSwitchMixin._handle_model_switch(stub, typed)
    assert picks == [("", "claude-code"), ("", "codex"), ("", "codex_app_server"), ("", "hermes"), ("", "auto"), ("x", "codex")]
    CLIModelSwitchMixin._handle_model_switch(stub, "/model --runtime codex --global")
    CLIModelSwitchMixin._handle_model_switch(stub, "/model --global --runtime codex_app_server")
    assert toggles == ["/model codex", "/model codex_app_server"]


def _gateway_event(text):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    return MessageEvent(text=text, source=SessionSource(platform=Platform.MATRIX, user_id="@u:x", chat_id="!r:x",
                                                       user_name="u", chat_type="dm"))


def test_gateway_including_matrix_routes_by_the_same_rule_and_grants(monkeypatch):
    from gateway.run import GatewayRunner
    from gateway import slash_access
    runner = object.__new__(GatewayRunner)
    seen, granted = [], []

    async def selector(event):
        seen.append(("session", event.get_command_args()))

    async def toggle(event, args=None):
        seen.append(("profile", args))
    runner._handle_model_command_locked, runner._handle_codex_runtime_command = selector, toggle
    runner._model_switch_lock = contextlib.nullcontext
    runner._check_slash_access = lambda source, key: granted.append(key)
    for text in ("/model --runtime claude-code", "/model --runtime codex", "/model --runtime codex --global"):
        asyncio.run(runner._handle_model_command(_gateway_event(text)))
    assert seen == [("session", "--runtime claude-code"), ("session", "--runtime codex"), ("profile", "codex")]
    assert granted == ["model-runtime"]                    # only the config write needs the toggle's own grant
    assert slash_access.invocation_keys("model", "--runtime codex --session") == ("model",)


def test_tui_mirrors_a_session_choice_to_the_live_agent_and_never_the_toggle(monkeypatch):
    import tui_gateway.server as srv
    applied = []
    monkeypatch.setattr(srv, "_apply_model_switch", lambda sid, session, arg: applied.append(arg) or {"warning": ""})
    session = {"agent": types.SimpleNamespace(), "running": False}
    srv._mirror_slash_side_effects("sid", session, "/model --runtime codex")
    srv._mirror_slash_side_effects("sid", session, "/model --runtime codex --global")
    assert applied == ["--runtime codex"]

