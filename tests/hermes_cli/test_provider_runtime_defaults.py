"""Provider runtime policy through real config loading and credential/route resolution."""
import json

import pytest

from hermes_cli import runtime_provider as rp


POLICY = {"anthropic": "claude_code", "openai": "codex_app_server",
          "openai-codex": "codex_app_server"}


@pytest.fixture
def configured(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def write(runtime, **extra):
        config = {"model": {"provider": "openai", "default": "fixture-model"},
                  "runtime": runtime, **extra}
        (tmp_path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    return write


def resolve(provider, **kwargs):
    return rp.resolve_runtime_provider(
        requested=provider, explicit_api_key="fixture-key",
        explicit_base_url=f"https://api.{provider}.invalid/v1", **kwargs)


def test_provider_default_overrides_the_deprecated_codex_selector(configured):
    configured({"provider_defaults": {"openai": "default"}},
               model={"provider": "openai", "default": "fixture-model",
                      "openai_runtime": "codex_app_server"})
    assert resolve("openai")["api_mode"] == "chat_completions"


@pytest.mark.parametrize("field,key", [("provider_defaults", "anthropic"), ("model_defaults", "fixture-model")])
def test_an_invalid_model_or_provider_default_fails_before_execution(configured, field, key):
    configured({field: {key: "missing-runtime"}})
    with pytest.raises(rp.RuntimeSelectionError, match="unknown runtime"):
        resolve("anthropic")


@pytest.mark.parametrize("policy,match", [
    (["claude_code"], "provider_defaults must be a mapping"),
    ({"anthropic": ["claude_code"]}, "string runtime name"),
    ({"anthropic": "missing-runtime"}, "unknown runtime"),
    ({"anthropic": "codex_app_server"}, "unknown runtime 'codex_app_server'"),  # its plugin absent (loaded: plugin suite)
])
def test_invalid_or_incompatible_provider_policy_is_not_silently_ignored(configured, policy, match):
    configured({"provider_defaults": policy})
    with pytest.raises(rp.RuntimeSelectionError, match=match):
        resolve("anthropic")
