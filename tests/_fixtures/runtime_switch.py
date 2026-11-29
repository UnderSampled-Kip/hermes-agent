"""What a runtime plugin's compaction-policy switch tests share: a live agent stand-in and ``switch_model`` with
everything past the policy check stubbed, so a test sees only whether the switch committed."""
from types import SimpleNamespace

import pytest

import agent.agent_runtime_helpers as runtime_helpers
from agent.auto_compaction import AutoCompactionPolicy, policy_for


def live_agent(policy, provider):
    return SimpleNamespace(
        model="old-model", provider=provider, requested_provider=provider, base_url="https://source.example/v1",
        api_mode=policy.api_mode, api_key="synthetic", client=object(), _client_kwargs={},
        _primary_runtime={"binding": "source"}, _codex_session=object(), _credential_pool=None,
        _credential_pool_entry_id=None, _transport_cache={}, _read_reasoning_echo_from_config=lambda: False,
        auto_compaction_policy=policy, codex_app_server_auto_compaction=policy.mode,
        runtime_capabilities={"source": True}, _anthropic_prompt_cache_policy=lambda **_kwargs: (False, False),
    )


def stub_switch(monkeypatch):
    """The client builds ``switch_model`` made (empty: the switch stopped before any route mutation)."""
    builds = []
    monkeypatch.setattr(runtime_helpers, "_build_switched_client", lambda a, *_args: (builds.append(1), setattr(a, "client", object())))
    monkeypatch.setattr(runtime_helpers, "sync_credential_pool_entry_id", lambda *_args: None)
    from agent import credential_pool
    monkeypatch.setattr(credential_pool, "load_pool", lambda *_args: None)
    monkeypatch.setattr(runtime_helpers, "_resolve_switch_context_length", lambda *_args: ([], None))
    import agent.chat_completion_helpers as chat_helpers
    monkeypatch.setattr(chat_helpers, "_reset_stale_streak", lambda *_args: None)
    monkeypatch.setattr(runtime_helpers, "_build_primary_runtime_snapshot", lambda *_args: {"destination": True})
    monkeypatch.setattr(runtime_helpers, "_retire_stale_runtime_sessions", lambda *_args: None)
    monkeypatch.setattr(runtime_helpers, "_finish_switch", lambda *_args: None)
    monkeypatch.setattr(runtime_helpers, "_persist_switch_billing_route", lambda *_args: None)
    return builds


def assert_switch_refused_unchanged(monkeypatch, policy, source_provider, target, target_provider, diagnostic):
    agent = live_agent(policy, source_provider)
    fields = ("model", "provider", "base_url", "api_mode", "_codex_session", "_primary_runtime", "auto_compaction_policy",
              "client", "api_key", "runtime_capabilities")
    original = [getattr(agent, field) for field in fields]
    builds = stub_switch(monkeypatch)
    with pytest.raises(ValueError, match=diagnostic):
        runtime_helpers.switch_model(agent, "new-model", target_provider, api_key="new-key",
                                     base_url="https://destination.example/v1", api_mode=target)
    assert builds == [] and [getattr(agent, field) for field in fields] == original


def assert_explicit_native_follows_every_runtime(monkeypatch):
    """An explicit ``compression.auto: native`` stays the policy across Hermes -> Claude Code -> Codex -> Hermes."""
    agent = live_agent(AutoCompactionPolicy("native", 150_000, "compression.auto", "chat_completions"), "openrouter")
    builds = stub_switch(monkeypatch)
    for model, provider, base_url, api_mode in (("claude-model", "anthropic", "https://api.anthropic.com", "claude_code"),
                                                ("codex-model", "openai-codex", "https://api.openai.com/v1", "codex_app_server"),
                                                ("hermes-model", "openrouter", "https://openrouter.ai/api/v1", "chat_completions")):
        runtime_helpers.switch_model(agent, model, provider, api_key="key", base_url=base_url, api_mode=api_mode)
        assert (agent.api_mode, policy_for(agent).mode, policy_for(agent).source) == (api_mode, "native", "compression.auto")
    assert builds == [1, 1, 1]
