"""A delegation route may carry an explicit ``runtime`` and may name a runtime-owned provider. Synthetic runtimes and
credential rung; no provider call."""
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr
from hermes_cli import runtime_provider
from tools.delegate_tool_routes import _clean_route, _route_to_task_route


class _Native(nr.AgentRuntime):
    def __init__(self, name, spellings, modes, creds):
        self.name = self.api_mode = name
        self.spellings, self.forward_api_modes, self.forward_credentials = spellings, modes, creds

    def eligible(self, provider, requested_provider=""):
        return False


@pytest.fixture(autouse=True)
def synthetic(monkeypatch):
    import providers
    from providers.base import ProviderProfile
    providers.list_providers()
    for name in ("_REGISTRY", "_ALIASES", "_SOURCES"):
        monkeypatch.setattr(providers, name, dict(getattr(providers, name)))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setitem(nr._REGISTRY, "claude_code", _Native("claude_code", ("claude-code",), ("anthropic_messages",), ("api_key", "bearer")))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Native("codex_app_server", ("codex",), ("codex_responses",), ("api_key",)))
    providers.register_provider(ProviderProfile(name="claude-code", runtime="claude_code", api_mode="anthropic_messages",
                                                auth_type="external_process", aux_fallback_provider="anthropic"))
    monkeypatch.setattr(runtime_provider, "load_config", lambda: {})
    wires = {"anthropic": "anthropic_messages", "openai": "codex_responses"}
    monkeypatch.setattr(runtime_provider, "_ladder_rungs", lambda requested, key, url, model: [{
        "provider": requested, "api_mode": wires.get(requested, "chat_completions"), "api_key": key or "synthetic-key",
        "base_url": url or "https://synthetic.invalid/v1", "source": "test"}])


def _creds(route):
    parent = SimpleNamespace(model="parent-model", provider="openrouter", base_url="https://x.invalid/v1", api_mode="chat_completions")
    return _route_to_task_route(route, parent, {}).creds


def test_the_runtime_key_survives_route_cleaning():
    assert _clean_route("b", {"provider": "openai", "model": "m", "runtime": "codex", "junk": 1}) == {
        "provider": "openai", "model": "m", "runtime": "codex"}


def test_a_runtime_owned_provider_route_needs_no_credential_or_url():
    claude = _creds({"provider": "claude-code", "model": "claude-opus-5-5"})
    assert (claude["provider"], claude["api_mode"], claude["model"], claude["api_key"]) == (
        "claude-code", "claude_code", "claude-opus-5-5", "")


def test_a_real_provider_route_with_a_runtime_key_is_forwarded():
    forwarded = _creds({"provider": "anthropic", "model": "claude-opus-5-5", "runtime": "claude-code"})
    assert (forwarded["provider"], forwarded["api_mode"], forwarded["api_key"]) == ("anthropic", "claude_code", "synthetic-key")
    plain = _creds({"provider": "anthropic", "model": "claude-opus-5-5"})
    assert (plain["api_mode"], plain["provider"]) == ("anthropic_messages", "anthropic")  # no runtime key: as before


def test_a_route_with_a_runtime_base_url_and_key_forwards_that_endpoint():
    creds = _creds({"provider": "anthropic", "model": "claude-opus-5-5", "runtime": "claude-code",
                    "base_url": "http://127.0.0.1:9/anthropic", "api_key": "sk-ant-route-synthetic"})
    assert (creds["api_mode"], creds["base_url"], creds["api_key"]) == (
        "claude_code", "http://127.0.0.1:9/anthropic", "sk-ant-route-synthetic")


def test_runtime_without_a_provider_and_unservable_pairings_are_refused():
    with pytest.raises(ValueError, match="without a provider"):
        _creds({"model": "m", "runtime": "codex"})
    with pytest.raises(ValueError, match="Use provider 'claude-code'"):
        _creds({"provider": "openrouter", "model": "m", "runtime": "claude_code"})
    with pytest.raises(ValueError, match="runs only on runtime 'claude_code'"):
        _creds({"provider": "claude-code", "model": "m", "runtime": "codex"})
