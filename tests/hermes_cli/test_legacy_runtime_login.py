"""The deprecated ``model.openai_runtime`` meant a runtime on its OWN login. With forwarding, the same key on a real
provider would hand that provider's credential (and billing) to the runtime: it is refused with the explicit choices
instead, never applied silently. A runtime-owned provider and the modern selectors are unaffected. Synthetic runtime,
providers and keys; nothing is resolved from a real account."""
import pytest

from agent import agent_runtime as nr
from hermes_cli import runtime_provider as rp

SECRET = "sk-synthetic-legacy-key"


class _Codexish(nr.AgentRuntime):
    name = api_mode = "codex_app_server"
    spellings, forward_api_modes, forward_credentials = ("codex",), ("codex_responses",), ("api_key",)

    def eligible(self, provider, requested_provider=""):
        return provider in {"codex_app_server", "openai"} or requested_provider in {"codex_app_server", "openai"}


@pytest.fixture(autouse=True)
def world(monkeypatch):
    import providers
    from providers.base import ProviderProfile
    providers.list_providers()
    for name in ("_REGISTRY", "_ALIASES", "_SOURCES"):
        monkeypatch.setattr(providers, name, dict(getattr(providers, name)))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(ProviderProfile(
        name="codex_app_server", runtime="codex_app_server", aux_fallback_provider="openai-codex", display_name="Codex",
        api_mode="codex_responses", auth_type="external_process"))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Codexish())
    cfg = {}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    return cfg


def _legacy(provider, requested=""):
    return rp.select_runtime(provider=provider, requested_provider=requested or provider, api_mode="codex_responses",
                             model_cfg={"provider": requested or provider, "openai_runtime": "codex_app_server"},
                             route={"provider": provider, "api_key": SECRET, "base_url": "https://synthetic.invalid/v1"})


def test_legacy_on_an_api_key_provider_is_refused_with_both_explicit_choices():
    with pytest.raises(rp.RuntimeSelectionError) as exc:
        _legacy("openai")
    message = str(exc.value)
    assert "`model.provider: codex_app_server` (its own login, as before)" in message
    assert "`runtime.provider_defaults: {openai: codex_app_server}`" in message and "billed to it" in message
    assert SECRET not in message


def test_legacy_on_hermes_chatgpt_login_offers_only_the_runtime_own_login():
    with pytest.raises(rp.RuntimeSelectionError) as exc:
        _legacy("openai-codex")
    assert "`model.provider: codex_app_server`" in str(exc.value) and "provider_defaults" not in str(exc.value)


def test_the_runtime_owned_provider_and_the_modern_selector_are_unaffected(world):
    assert _legacy("codex_app_server") == "codex_app_server"
    world["runtime"] = {"provider_defaults": {"openai": "codex_app_server"}}   # the explicit, forwarding choice
    assert _legacy("openai") == "codex_app_server"


def test_a_missing_runtime_plugin_names_where_to_look(monkeypatch):
    monkeypatch.delitem(nr._REGISTRY, "codex_app_server")
    with pytest.raises(rp.RuntimeSelectionError, match="hermes plugins list"):
        rp.select_runtime(provider="openai", api_mode="codex_responses", model_cfg={"openai_runtime": "codex_app_server"})
