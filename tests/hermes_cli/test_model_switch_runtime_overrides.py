"""`/model` preserves the selected execution runtime (profile `runtime.agent` or the switch's explicit `runtime`), through the
real `switch_model` pipeline and `resolve_runtime_provider`; synthetic credential rung/catalog (no provider calls)."""
from types import SimpleNamespace

import pytest

from hermes_cli import model_switch, runtime_provider


@pytest.fixture
def explicit(monkeypatch):
    def run(config, *, rung_provider, wire, current_provider, current_model, target, **kw):
        monkeypatch.setattr(runtime_provider, "load_config", lambda: config)
        monkeypatch.setattr(runtime_provider, "_ladder_rungs", lambda requested, key, url, model: [{
            "provider": rung_provider, "api_mode": wire, "api_key": key or "synthetic",
            "base_url": url or "https://synthetic.invalid/v1", "source": "test"}])
        monkeypatch.setattr(model_switch, "_validate_switch", lambda st: None)
        return model_switch.switch_model(target, current_provider, current_model, **kw)
    return run


USER_PROVIDERS = {"mygw": {"base_url": "https://gw.invalid/v1", "api_key": "caller-key"}}


def test_user_provider_block_keeps_the_callers_endpoint_and_key_with_default_runtime(explicit):
    ok = explicit({"model": {"provider": "mygw", "default": "m"}, "runtime": {"agent": "default"}}, rung_provider="custom",
                  wire="chat_completions", current_provider="mygw", current_model="m", target="gw-model",
                  explicit_provider="mygw", user_providers=USER_PROVIDERS)
    assert ok.success and ok.api_mode == "chat_completions" and ok.base_url == "https://gw.invalid/v1" and ok.api_key == "caller-key"


def test_bare_custom_and_direct_alias_endpoints_take_the_ordinary_runtime_only(explicit, monkeypatch):
    kw = dict(rung_provider="custom", wire="chat_completions", current_provider="custom", current_model="a", target="b",
              explicit_provider="custom", current_base_url="http://local.invalid/v1", current_api_key="k")
    ok = explicit({"model": {"provider": "custom", "default": "a"}}, **kw)
    assert ok.success and ok.base_url == "http://local.invalid/v1"
    assert not explicit({"model": {"provider": "custom"}, "runtime": {"agent": "claude_code"}}, **kw).success
    assert not explicit({"runtime": {"provider_defaults": {"custom": "claude_code"}}}, **kw).success
    assert not explicit({"runtime": {"model_defaults": {"b": "claude_code"}}}, **kw).success
    unknown = explicit({"runtime": {"provider_defaults": {"custom": "missing-runtime"}}}, **kw)
    assert not unknown.success and "unknown runtime" in unknown.error_message
    monkeypatch.setattr(model_switch, "_ensure_direct_aliases", lambda: None)
    monkeypatch.setitem(model_switch.DIRECT_ALIASES, "gwalias", model_switch.DirectAlias("gw-model", "custom", "http://alias.invalid/v1"))
    akw = dict(rung_provider="custom", wire="chat_completions", current_provider="custom", current_model="a",
               target="gwalias", current_base_url="http://local.invalid/v1", current_api_key="k")
    assert explicit({"model": {"provider": "custom"}}, **akw).success
    assert not explicit({"model": {"provider": "custom"}, "runtime": {"agent": "claude_code"}}, **akw).success
