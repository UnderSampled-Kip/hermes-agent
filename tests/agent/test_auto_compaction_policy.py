"""Runtime-neutral controls: explicit choices win; native defaults are never host estimates."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.agent_init import _parse_compression_config


def host(mode="codex_app_server"):
    return SimpleNamespace(api_mode=mode, model="test-model", provider="custom",
                           _compression_threshold_autoraised=None)


def test_ordinary_hermes_native_uses_hermes_compressor_threshold():
    from agent.agent_init import _parse_compression_config
    from agent.auto_compaction import status_line
    agent = host("chat_completions")
    agent.context_compressor = SimpleNamespace(threshold_tokens=96_000)
    policy = _parse_compression_config(agent, {"compression": {"auto": "native"}}).auto_policy
    agent.auto_compaction_policy = policy

    assert policy.mode == "native"
    assert "Hermes" in status_line(agent)
    assert "96,000" in status_line(agent)
    assert "not reported" not in status_line(agent)


def test_ordinary_native_compacts_through_hermes_context_compressor(tmp_path, monkeypatch):
    import contextlib
    import io
    from hermes_state import SessionDB

    from hermes_cli import config as config_mod

    config = {
        "compression": {
            "auto": "native", "enabled": True, "threshold": 0.5,
            "target_ratio": 0.2, "protect_first_n": 3, "protect_last_n": 4,
        },
        "prompt_caching": {"cache_ttl": "5m"}, "sessions": {}, "bedrock": {},
    }
    monkeypatch.setattr(config_mod, "load_config", lambda: config)
    monkeypatch.setattr(config_mod, "load_config_readonly", lambda: config)
    db = SessionDB(db_path=tmp_path / "state.db")
    session_id = "ordinary-native-compaction"
    db.create_session(session_id, source="cli")
    with (
        contextlib.redirect_stdout(io.StringIO()),
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        from run_agent import AIAgent
        agent = AIAgent(
            base_url="https://openrouter.ai/api/v1", api_key="test-key", model="test/model",
            enabled_toolsets=[], disabled_toolsets=[], quiet_mode=True, skip_memory=True,
            skip_context_files=True, session_db=db, session_id=session_id,
        )
    assert agent.auto_compaction_policy.mode == "native"

    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + ("x" * 300)}
        for i in range(40)
    ]
    agent._compression_feasibility_checked = True
    with (
        patch.object(
            agent.context_compressor, "_generate_summary", return_value="summary of earlier turns",
        ) as summarize,
        patch("agent.turn_context._review_fork_first_request_pending", return_value=False),
        patch("agent.turn_context._should_run_preflight_estimate", return_value=True),
        patch("agent.turn_context._preflight_request_tokens", return_value=100_001),
    ):
        from agent.turn_context_compaction import CompactionOutcome, _preflight_compression
        agent.context_compressor.threshold_tokens = 100_000
        agent._request_pressure_anchored = True
        agent.max_compression_attempts = 1
        outcome = CompactionOutcome(messages, "system", messages, 0)
        _preflight_compression(agent, outcome, "system", messages[0], "default")

    assert summarize.called
    assert outcome.compressed
    assert len(outcome.messages) < len(messages)


def test_deprecated_key_is_codex_only_and_new_selector_wins(caplog):
    policy = _parse_compression_config(host(), {"compression": {"codex_app_server_auto": "hermes"}}).auto_policy
    assert policy.mode == "hermes"
    assert "deprecated" in caplog.text


def test_yaml_false_means_off_but_empty_selector_does_not_fall_back():
    from agent.auto_compaction import resolve_policy
    assert resolve_policy({"auto": False}, "claude_code").mode == "off"
    with pytest.raises(ValueError, match="must be native, hermes or off"):
        resolve_policy({"auto": "", "codex_app_server_auto": "hermes"}, "codex_app_server")


def test_a_usage_less_turn_after_a_native_compaction_brakes_the_next_attempts():
    """The compaction could not be priced, so automatic retries wait out the shared cooldown instead of running every turn."""
    from agent.native_runtime_host import _usage_less_after_compaction
    cooldowns = []
    compressor = SimpleNamespace(update_from_response=lambda usage: None, note_usage_less_response=lambda: None,
                                 _record_compression_failure_cooldown=lambda seconds, reason: cooldowns.append(seconds))
    agent = SimpleNamespace(_native_compaction_awaiting_usage=True)
    _usage_less_after_compaction(agent, compressor)
    assert agent._native_compaction_awaiting_usage is False and len(cooldowns) == 1 and cooldowns[0] > 0


@pytest.mark.parametrize("raw, expected", [
    (0, None), (-5, None), ("0", None), ("lots", None), (True, 1),
    (100_000.0, 100_000), ("100000", 100_000), (150_000, 150_000),
])
def test_ordinary_threshold_tokens_parse_as_upstream_accepted_them(raw, expected):
    """An ordinary Hermes route never refuses a threshold_tokens value upstream accepted: the policy and the
    compressor cap agree with upstream's lenient parsing (non-positive or garbage: the ratio-only cap)."""
    settings = _parse_compression_config(host("chat_completions"), {"compression": {"threshold_tokens": raw}})
    assert settings.threshold_tokens == expected
    assert settings.auto_policy.mode == "hermes" and settings.auto_policy.token_limit == expected


@pytest.mark.parametrize("raw", [0, -5, "lots", True, 100_000.5])
def test_native_threshold_tokens_stay_strict(raw, monkeypatch):
    from agent import agent_runtime
    from agent.auto_compaction import resolve_policy
    from agent.native_runtime_host import NativeRuntime

    class _Native(NativeRuntime):
        name = api_mode = "example_native"
        session_attr = "_example_session"

        def eligible(self, provider, requested_provider=""):
            return False

    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    agent_runtime.register_runtime(_Native())
    with pytest.raises(ValueError, match="positive integer"):
        resolve_policy({"threshold_tokens": raw}, "example_native")
