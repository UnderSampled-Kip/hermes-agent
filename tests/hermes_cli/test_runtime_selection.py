"""Execution runtime is an explicit choice (profile `runtime.agent` default, per-run/session override), independent of
model/provider/credentials. Real `resolve_runtime_provider` with a synthetic credential rung; no provider calls."""
import pytest

from hermes_cli import runtime_provider as rp

ANTHROPIC_RUNG = {"provider": "anthropic", "api_mode": "anthropic_messages", "api_key": "k", "base_url": "https://api.anthropic.invalid",
                  "source": "t"}


@pytest.fixture
def resolve(monkeypatch):
    def run(config, rung=ANTHROPIC_RUNG, **kw):
        monkeypatch.setattr(rp, "load_config", lambda: config)
        monkeypatch.setattr(rp, "_ladder_rungs", lambda *a, **k: [dict(rung)])
        return rp.resolve_runtime_provider(requested=rung["provider"], **kw)
    return run


def test_removed_selectors_have_no_effect(resolve):
    legacy = {"model": {"provider": "anthropic", "default": "m", "anthropic_runtime": "claude_code",
                        "runtime_overrides": {"m": "claude_code"}}}
    assert resolve(legacy)["api_mode"] == "anthropic_messages"
