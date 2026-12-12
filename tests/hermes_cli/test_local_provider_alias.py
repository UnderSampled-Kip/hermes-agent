"""This installation's ``codex`` (local-hacks): the Codex runtime's own login, as our configs meant it before the plugin's
provider became ``codex_app_server``. Upstream's own spelling (``codex`` = ``openai-codex``) is untouched elsewhere."""
import pytest

from hermes_cli import runtime_provider as rp


@pytest.fixture
def owned(monkeypatch):
    import providers
    from providers.base import ProviderProfile
    providers.list_providers()
    for name in ("_REGISTRY", "_ALIASES", "_SOURCES"):
        monkeypatch.setattr(providers, name, dict(getattr(providers, name)))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(ProviderProfile(
        name="codex_app_server", runtime="codex_app_server", aux_fallback_provider="openai-codex", display_name="Codex",
        api_mode="codex_responses", auth_type="external_process"))
    monkeypatch.setattr(rp, "_ladder_rungs", lambda *a: pytest.fail("Codex's own login resolves no Hermes credential"))
    monkeypatch.setattr(rp, "select_runtime", lambda **kw: "codex_app_server")


@pytest.mark.parametrize("source", ["explicit", "config"])
def test_our_codex_means_the_codex_runtimes_own_login_never_hermess_chatgpt_login(owned, monkeypatch, source):
    monkeypatch.setattr(rp, "_get_model_config", lambda: {"provider": "Codex"})
    route = rp.resolve_runtime_provider(requested="codex" if source == "explicit" else None)
    assert route["provider"] == route["requested_provider"] == "codex_app_server" and route["api_key"] == ""


def test_other_names_and_auto_pass_through(monkeypatch):
    monkeypatch.setattr(rp, "_get_model_config", lambda: {})
    assert rp.resolve_requested_provider("openai-codex") == "openai-codex"
    assert rp.resolve_requested_provider("codex_app_server") == "codex_app_server"
    monkeypatch.delenv("HERMES_INFERENCE_PROVIDER", raising=False)
    assert rp.resolve_requested_provider(None) == "auto"
