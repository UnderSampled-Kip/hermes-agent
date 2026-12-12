"""Runtime-owned providers (``codex_app_server``, ``claude-code``), explicit runtime names, and a real provider forwarded to a native
runtime. Synthetic runtimes and credential rungs; no provider call, no CLI."""
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr
from hermes_cli import runtime_provider as rp


class _Native(nr.AgentRuntime):
    def __init__(self, name, spellings, modes, creds):
        self.name = self.api_mode = name
        self.spellings, self.forward_api_modes, self.forward_credentials = spellings, modes, creds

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
    monkeypatch.setitem(nr._REGISTRY, "claude_code", _Native("claude_code", ("claude-code",), ("anthropic_messages",), ("api_key", "bearer")))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Native(
        "codex_app_server", ("codex",), ("codex_responses", "chat_completions"), ("api_key",)))
    providers.register_provider(ProviderProfile(
        name="codex_app_server", runtime="codex_app_server", aux_fallback_provider="openai-codex", display_name="Codex",
        api_mode="codex_responses", auth_type="external_process"))
    providers.register_provider(ProviderProfile(
        name="claude-code", runtime="claude_code", aux_fallback_provider="anthropic", display_name="Claude Code",
        api_mode="anthropic_messages", auth_type="external_process"))
    cfg = {}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    return cfg


def _rung(monkeypatch, provider, wire, key="sk-synthetic-key", url="https://synthetic.invalid/v1"):
    monkeypatch.setattr(rp, "_ladder_rungs", lambda requested, k, u, m: [{
        "provider": provider, "api_mode": wire, "api_key": key, "base_url": url, "source": "test"}])


def test_an_owned_provider_implies_its_runtime_with_no_defaults_entry():
    assert rp.select_runtime(provider="codex_app_server", api_mode="codex_responses") == "codex_app_server"
    assert rp.select_runtime(provider="claude-code", api_mode="anthropic_messages") == "claude_code"
    # Naming the same runtime (any spelling) is fine.
    assert rp.select_runtime(provider="codex_app_server", api_mode="x", explicit="codex") == "codex_app_server"
    assert rp.select_runtime(provider="claude-code", api_mode="x", explicit="claude_code") == "claude_code"


@pytest.mark.parametrize("explicit, pin", [("claude_code", None), ("default", None), ("hermes", None), (None, "claude_code")])
def test_pairing_an_owned_provider_with_another_runtime_is_a_clear_error(world, explicit, pin):
    if pin:
        world["runtime"] = {"agent": pin}
    with pytest.raises(rp.RuntimeSelectionError, match="provider 'codex_app_server' runs only on runtime 'codex_app_server'"):
        rp.select_runtime(provider="codex_app_server", api_mode="codex_responses", explicit=explicit)


def test_resolving_an_owned_provider_resolves_no_hermes_credential(monkeypatch):
    monkeypatch.setattr(rp, "_ladder_rungs", lambda *a: pytest.fail("the ladder must not run for a runtime-owned provider"))
    rt = rp.resolve_runtime_provider(requested="claude-code")
    assert rt == {"provider": "claude-code", "api_mode": "claude_code", "base_url": "", "api_key": "",
                  "source": "runtime-login", "requested_provider": "claude-code"}
    with pytest.raises(rp.RuntimeSelectionError, match="cannot be paired"):
        rp.resolve_runtime_provider(requested="codex_app_server", runtime_selection="claude_code")


def test_a_registered_name_outranks_the_legacy_spelling_it_shares():
    import providers
    from hermes_cli import auth, models
    from hermes_cli import providers as hp
    assert providers.get_provider_profile("codex_app_server").name == "codex_app_server"
    assert providers.get_provider_profile("openai-codex").name == "openai-codex"
    for fn in (hp.normalize_provider, models.normalize_provider, auth.resolve_provider):
        assert fn("codex_app_server") == "codex_app_server" and fn("claude-code") == "claude-code"
    assert hp.normalize_provider("claude") == "anthropic"  # the other legacy spellings are untouched


def test_upstreams_codex_spelling_of_its_chatgpt_login_is_left_alone():
    """The Codex runtime's own provider is ``codex_app_server``: ``codex`` stays upstream's name for ``openai-codex``, and
    as a RUNTIME name it still means the Codex runtime."""
    import providers
    from hermes_cli import auth
    assert providers.get_provider_profile("codex").name == "openai-codex" and auth.resolve_provider("codex") == "openai-codex"
    assert rp.runtime_owned_profile("codex") is None
    assert rp.canonical_runtime_name("codex") == "codex_app_server"


def test_runtime_names_accept_their_spellings(world):
    from agent.agent_runtime import get_runtime
    assert get_runtime("codex").name == "codex_app_server" and get_runtime("claude-code").name == "claude_code"
    assert get_runtime("hermes").name == "default" and get_runtime("CODEX_APP_SERVER").name == "codex_app_server"
    world["runtime"] = {"agent": "codex"}
    assert rp.select_runtime(provider="openai", api_mode="codex_responses", route={"api_key": "k"}) == "codex_app_server"
    assert rp.canonical_runtime_name("Claude-Code") == "claude_code" and rp.canonical_runtime_name("hermes") == "default"
    assert rp.canonical_runtime_name("nope") == "nope"


def test_a_real_provider_on_a_native_runtime_is_forwarded_its_resolved_route(monkeypatch, world, caplog):
    _rung(monkeypatch, "anthropic", "anthropic_messages", key="sk-ant-api-synthetic", url="https://api.anthropic.com")
    rt = rp.resolve_runtime_provider(requested="anthropic", runtime_selection="claude-code")
    assert (rt["provider"], rt["api_mode"], rt["api_key"], rt["base_url"]) == (
        "anthropic", "claude_code", "sk-ant-api-synthetic", "https://api.anthropic.com")
    agent = SimpleNamespace(provider="anthropic", base_url=rt["base_url"], api_key=rt["api_key"], model="claude-opus-5-5")
    route = rp.forwarded_route(agent, nr.get_runtime("claude_code"))
    assert route == {"provider": "anthropic", "base_url": "https://api.anthropic.com", "api_key": "sk-ant-api-synthetic",
                     "wire_api_mode": "anthropic_messages", "credential_kind": "api_key"}
    # An OAuth/setup token is a bearer, which Claude Code takes; the forwarding is logged, never the secret.
    _rung(monkeypatch, "anthropic", "anthropic_messages", key="sk-ant-oat01-synthetic")
    with caplog.at_level("WARNING"):
        rp._FORWARD_WARNED.clear()
        rp.resolve_runtime_provider(requested="anthropic", runtime_selection="claude_code")
    assert "claude_code runs on provider anthropic" in caplog.text and "synthetic" not in caplog.text
    assert rp.credential_kind("anthropic", "sk-ant-oat01-x") == "bearer"


def test_forwarding_is_refused_with_the_right_provider_named(monkeypatch):
    # a wire format the runtime cannot speak
    _rung(monkeypatch, "openrouter", "chat_completions")
    with pytest.raises(rp.RuntimeSelectionError, match=r"endpoint speaks chat_completions.*Use provider 'claude-code'"):
        rp.resolve_runtime_provider(requested="openrouter", runtime_selection="claude_code")
    # a login credential no runtime can carry (Hermes's ChatGPT OAuth)
    _rung(monkeypatch, "openai-codex", "codex_responses", key="chatgpt-oauth-synthetic")
    with pytest.raises(rp.RuntimeSelectionError, match=r"login.*Use provider 'codex_app_server'"):
        rp.resolve_runtime_provider(requested="openai-codex", runtime_selection="codex_app_server")
    # nothing to forward
    _rung(monkeypatch, "openai", "codex_responses", key="")
    with pytest.raises(rp.RuntimeSelectionError, match="no credential"):
        rp.resolve_runtime_provider(requested="openai", runtime_selection="codex_app_server")
    # a bearer is not something Codex can inject
    _rung(monkeypatch, "anthropic", "anthropic_messages", key="sk-ant-oat01-synthetic")
    with pytest.raises(rp.RuntimeSelectionError, match="wire|speaks"):
        rp.resolve_runtime_provider(requested="anthropic", runtime_selection="codex_app_server")


def test_an_openai_key_is_forwarded_to_codex_and_the_owned_provider_forwards_nothing(monkeypatch):
    _rung(monkeypatch, "openai", "codex_responses", key="sk-openai-synthetic", url="https://api.openai.com/v1")
    rt = rp.resolve_runtime_provider(requested="openai", runtime_selection="codex")
    assert rt["api_mode"] == "codex_app_server" and rt["api_key"] == "sk-openai-synthetic"
    codex = nr.get_runtime("codex_app_server")
    agent = SimpleNamespace(provider="openai", base_url=rt["base_url"], api_key=rt["api_key"], model="gpt-6.1-sol")
    assert rp.forwarded_route(agent, codex)["wire_api_mode"] == "codex_responses"
    owned = SimpleNamespace(provider="codex_app_server", base_url="", api_key="", model="gpt-6.1-sol")
    assert rp.forwarded_route(owned, codex) is None


def test_the_default_path_is_unchanged(monkeypatch):
    _rung(monkeypatch, "anthropic", "anthropic_messages", key="sk-ant-api-synthetic")
    assert rp.resolve_runtime_provider(requested="anthropic")["api_mode"] == "anthropic_messages"
    assert rp.resolve_runtime_provider(requested="anthropic", runtime_selection="hermes")["api_mode"] == "anthropic_messages"
    assert rp.forwarded_route(SimpleNamespace(provider="anthropic", base_url="u", api_key="k", model="m"),
                              nr.get_runtime("default")) is None


def test_a_runtime_without_forwarding_support_keeps_the_old_eligibility_rule(monkeypatch, world):
    class Legacy(nr.AgentRuntime):
        name = api_mode = "legacy_rt"
        def eligible(self, provider, requested_provider=""):
            return provider == "openai"
    monkeypatch.setitem(nr._REGISTRY, "legacy_rt", Legacy())
    assert rp.select_runtime(provider="openai", api_mode="chat_completions", explicit="legacy_rt") == "legacy_rt"
    with pytest.raises(rp.RuntimeSelectionError, match="cannot serve provider 'xai'"):
        rp.select_runtime(provider="xai", api_mode="codex_responses", explicit="legacy_rt")


def test_an_explicit_runtime_from_the_environment_outranks_the_profile_pin(monkeypatch, world):
    _rung(monkeypatch, "openai", "codex_responses", key="sk-openai-synthetic")
    world["runtime"] = {"agent": "default"}
    monkeypatch.setenv("HERMES_INFERENCE_RUNTIME", "codex")
    assert rp.resolve_runtime_provider(requested="openai")["api_mode"] == "codex_app_server"


def test_auxiliary_calls_of_an_owned_provider_use_its_fallback_provider():
    from agent import auxiliary_client as ac
    assert ac._aux_main_provider("claude-code") == "anthropic" and ac._aux_main_provider("codex_app_server") == "openai-codex"
    assert ac._aux_main_provider("anthropic") == "anthropic"
    assert ac._normalize_main_runtime({"provider": "Codex_App_Server", "requested_provider": "codex_app_server"})["provider"] == "openai-codex"


def test_an_owned_provider_builds_an_agent_client_without_hermes_credentials():
    from agent.agent_init import _build_client
    agent = SimpleNamespace(provider="codex_app_server", api_mode="codex_app_server", model="gpt-6.1-sol", quiet_mode=True,
                            _anthropic_client=object(), _is_anthropic_oauth=True)
    _build_client(agent, "", "", None)
    assert agent.client is None and agent._client_kwargs == {} and agent.api_key == "" and agent._primary_client_deferred


def test_runtime_flag_parses_and_cannot_be_global():
    from hermes_cli.model_switch import MODEL_SWITCH_ERR_RUNTIME_WITH_GLOBAL, parse_model_switch_args
    req = parse_model_switch_args("gpt-6.1-sol --provider openai --runtime codex")
    assert (req.target, req.explicit_provider, req.runtime, req.errors) == ("gpt-6.1-sol", "openai", "codex", ())
    assert parse_model_switch_args("—runtime codex").runtime == "codex"
    assert MODEL_SWITCH_ERR_RUNTIME_WITH_GLOBAL in parse_model_switch_args("--runtime codex --global").errors
    assert parse_model_switch_args("reset --runtime codex").errors  # reset takes no flags


def test_cli_runtime_flag_is_accepted_wherever_provider_is():
    from hermes_cli._parser import build_top_level_parser
    parser = build_top_level_parser()[0]
    ns = parser.parse_args(["chat", "--provider", "codex_app_server", "--runtime", "codex"])
    assert (ns.provider, ns.runtime) == ("codex_app_server", "codex")
    assert parser.parse_args(["--provider", "openai", "--runtime", "hermes", "-z", "hi"]).runtime == "hermes"


def test_a_stamped_route_is_judged_by_its_providers_wire_not_the_runtime_api_mode(monkeypatch):
    """The API server's locked session re-selects with the route's stamped api_mode (the runtime's own)."""
    assert rp.select_runtime(provider="anthropic", api_mode="claude_code", explicit="claude_code",
                             base_url="https://api.anthropic.com", target_model="claude-opus-5-5") == "claude_code"
    with pytest.raises(rp.RuntimeSelectionError, match="Use provider 'claude-code'"):
        rp.select_runtime(provider="openrouter", api_mode="claude_code", explicit="claude_code",
                          base_url="https://openrouter.ai/api/v1", target_model="m")


def test_only_a_hermes_held_login_is_uninjectable_an_anthropic_oauth_bearer_forwards(monkeypatch):
    """The distinction: an Anthropic OAuth/setup/adopted token IS forwarded (as a bearer); a provider whose auth is a
    Hermes OAuth/device login (openai-codex's ChatGPT login) is refused, whatever token it resolves to."""
    assert rp.credential_kind("anthropic", "sk-ant-oat01-adopted-synthetic") == "bearer"
    assert rp.credential_kind("anthropic", "sk-ant-api03-synthetic") == "api_key"
    assert rp.credential_kind("openai", "sk-openai-synthetic") == "api_key"
    assert rp.credential_kind("openai-codex", "jwt-synthetic", auth_type="oauth_external") == "login"
    assert rp.credential_kind("anthropic", "") == "none"
    _rung(monkeypatch, "anthropic", "anthropic_messages", key="sk-ant-oat01-adopted-synthetic", url="https://api.anthropic.com")
    rt = rp.resolve_runtime_provider(requested="anthropic", runtime_selection="claude_code")
    agent = SimpleNamespace(provider="anthropic", base_url=rt["base_url"], api_key=rt["api_key"], model="claude-opus-5-5")
    assert rp.forwarded_route(agent, nr.get_runtime("claude_code"))["credential_kind"] == "bearer"
    _rung(monkeypatch, "openai-codex", "codex_responses", key="chatgpt-oauth-synthetic", url="https://chatgpt.com/backend-api/codex")
    with pytest.raises(rp.RuntimeSelectionError, match=r"Hermes-held OAuth/device login.*Use provider 'codex_app_server'"):
        rp.resolve_runtime_provider(requested="openai-codex", runtime_selection="codex_app_server")


def test_forwarded_route_classifies_a_login_provider_as_a_login_not_a_key():
    """The handoff and the selection share one classification, so a Hermes ChatGPT login can never reach a plugin as a key."""
    agent = SimpleNamespace(provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex",
                            api_key="chatgpt-oauth-synthetic", model="gpt-6.1-sol")
    route = rp.forwarded_route(agent, nr.get_runtime("codex_app_server"))
    assert route["credential_kind"] == "login"


def _codex_login_agent():
    """A live agent on the ChatGPT-login ``openai-codex`` route (bare ``__new__``, as the switch_model tests build it)."""
    from run_agent import AIAgent
    from agent.context_compressor import ContextCompressor
    agent = AIAgent.__new__(AIAgent)
    agent.model, agent.provider, agent.api_mode = "gpt-6.1-sol", "openai-codex", "codex_responses"
    agent.base_url, agent.api_key = "https://chatgpt.com/backend-api/codex", "codex-login-synthetic"
    agent.client, agent.quiet_mode, agent._config_context_length, agent._primary_runtime = object(), True, None, {}
    agent._client_kwargs = {"api_key": agent.api_key, "base_url": agent.base_url}
    agent.context_compressor = ContextCompressor(
        model=agent.model, threshold_percent=0.5, base_url=agent.base_url, api_key=agent.api_key,
        provider=agent.provider, quiet_mode=True, config_context_length=None)
    return agent


def _gateway_switch(agent, target, provider, current_provider):
    """The gateway's /model path: resolve with ``model_switch.switch_model``, then swap the cached agent in place."""
    from gateway.run import GatewayRunner
    from gateway.slash_commands_model import _ModelSwitchContext
    from hermes_cli import model_switch
    result = model_switch.switch_model(
        target, current_provider, agent.model, current_base_url=agent.base_url, current_api_key=agent.api_key,
        explicit_provider=provider)
    assert result.success, result.error_message
    runner = object.__new__(GatewayRunner)
    runner._cached_agent_for = lambda key: agent
    ctx = _ModelSwitchContext(session_key="k", source=None, config_path=None, persist_global=False,
                              current_model=agent.model, current_provider=current_provider)
    return result, runner._switch_cached_agent_model(result, ctx, picker=False)


def test_model_switch_into_an_owned_provider_takes_its_runtime_and_drops_the_old_route(monkeypatch):
    """``/model claude-opus-5-5 --provider claude-code`` from a Codex-login session: the owned provider has no endpoint
    by design, so the switch selects its runtime and leaves nothing of the old route (URL, key, client) behind."""
    from hermes_cli import model_switch
    monkeypatch.setattr(model_switch, "_validate_switch", lambda st: None)
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **k: 1_000_000)
    agent = _codex_login_agent()
    result, error = _gateway_switch(agent, "claude-opus-5-5", "claude-code", "openai-codex")
    assert (result.target_provider, result.base_url, result.api_key, result.api_mode) == (
        "claude-code", "", "", "claude_code")
    assert error is None
    assert (agent.provider, agent.model, agent.api_mode) == ("claude-code", "claude-opus-5-5", "claude_code")
    assert (agent.base_url, agent.api_key, agent.client, agent._client_kwargs) == ("", "", None, {})
    assert agent._credential_pool is None and agent._primary_runtime["api_key"] == ""
    assert rp.forwarded_route(agent, nr._REGISTRY["claude_code"]) is None

    # And back: the real provider's own resolved route comes back, nothing of the owned one carries over.
    _rung(monkeypatch, "openai-codex", "codex_responses", key="codex-login-synthetic",
          url="https://chatgpt.com/backend-api/codex")
    _, error = _gateway_switch(agent, "gpt-6.1-sol", "openai-codex", "claude-code")
    assert error is None
    assert (agent.provider, agent.api_mode, agent.base_url, agent.api_key) == (
        "openai-codex", "codex_responses", "https://chatgpt.com/backend-api/codex", "codex-login-synthetic")


def test_an_endpointless_switch_to_a_real_provider_still_fails_closed(monkeypatch):
    """The owned-provider exemption is the registered profile, not an empty URL: a real provider (or an owned name whose
    plugin is not loaded) with no resolved endpoint is refused and the old route survives intact."""
    import providers
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **k: 272_000)
    agent = _codex_login_agent()
    before = (agent.model, agent.provider, agent.api_mode, agent.base_url, agent.api_key, agent.client)
    with pytest.raises(ValueError, match="no base_url resolved"):
        agent.switch_model("some-model", "openrouter", api_key="sk-or-synthetic", base_url="")
    providers._REGISTRY.pop("claude-code")
    with pytest.raises(ValueError, match="no base_url resolved"):
        agent.switch_model("claude-opus-5-5", "claude-code", api_key="", base_url="", api_mode="claude_code")
    assert (agent.model, agent.provider, agent.api_mode, agent.base_url, agent.api_key, agent.client) == before
