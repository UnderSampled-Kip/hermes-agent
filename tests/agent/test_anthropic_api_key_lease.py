"""A pool-leased Anthropic API key stays the credential every request carries.

Regression: before every request ``_create_request_anthropic_client`` asked ``_try_refresh_anthropic_client_credentials``
for a newer token, and that resolver (env -> OAuth pool entries -> ~/.claude/.credentials.json) returned the Claude Code
OAuth login, so a worker leased onto the API key was silently rebuilt with OAuth and billed to the subscription.
Refresh is now OAuth -> newer OAuth only, and a request whose credential differs from the lease logs a WARNING and
reports it through the ``credential`` identity."""

from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import credential_identity

API_KEY = "sk-ant-api03-" + "k" * 40
OAUTH_DISK = "sk-ant-oat01-" + "d" * 40
OAUTH_OLD = "sk-ant-oat01-" + "o" * 40
OAUTH_NEW = "sk-ant-oat01-" + "n" * 40


@pytest.fixture()
def claude_code_login_on_disk(tmp_path, monkeypatch):
    """A valid, unexpired Claude Code login in the place the resolver looks, and no env credentials."""
    cfg = tmp_path / "claude"
    cfg.mkdir()
    (cfg / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": OAUTH_DISK, "refreshToken": "r" * 40, "expiresAt": int(time.time() * 1000) + 3_600_000}}))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    for name in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return cfg


def _entry(entry_id, auth_type, key, source):
    return SimpleNamespace(id=entry_id, label=entry_id, auth_type=auth_type, source=source, priority=0,
                           provider="anthropic", runtime_api_key=key, access_token=key)


class _Pool:
    def __init__(self, *entries):
        self._entries = list(entries)

    def entries(self):
        return list(self._entries)

    def entry_id_for_api_key(self, hint=None):
        matches = [e for e in self._entries if e.runtime_api_key == hint]
        return matches[0].id if len(matches) == 1 else None


def _anthropic_agent(token):
    from run_agent import AIAgent

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(api_key=token, base_url="https://api.anthropic.com", provider="anthropic",
                        api_mode="anthropic_messages", model="claude-sonnet-4-6", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    return agent


def test_api_key_lease_survives_requests_with_a_claude_code_login_on_disk(claude_code_login_on_disk):
    from agent.anthropic_credentials import resolve_anthropic_token

    # The environment reproduces the incident: the resolver itself would hand back the Claude Code login.
    assert resolve_anthropic_token(model="claude-sonnet-4-6") == OAUTH_DISK

    agent = _anthropic_agent(API_KEY)
    agent._credential_pool = _Pool(_entry("api-key-1", "api_key", API_KEY, "manual"))
    agent._credential_pool_entry_id = "api-key-1"
    assert agent._is_anthropic_oauth is False
    built = []
    with patch("agent.anthropic_adapter.build_anthropic_client",
               side_effect=lambda token, *a, **kw: built.append(token) or MagicMock()):
        for _ in range(3):
            agent._create_request_anthropic_client(reason="test")
        assert agent._try_refresh_anthropic_client_credentials() is False  # the 401-recovery entry point too
    assert set(built) <= {API_KEY} and agent._anthropic_api_key == API_KEY == agent.api_key
    assert agent._is_anthropic_oauth is False
    identity = credential_identity.agent_credential(agent)
    assert (identity["id"], identity["auth_type"]) == ("api-key-1", "api_key") and "mismatch" not in identity


def test_oauth_refresh_still_moves_to_the_newer_token(claude_code_login_on_disk):
    agent = _anthropic_agent(OAUTH_OLD)
    assert agent._is_anthropic_oauth is True
    agent.context_compressor.api_key = OAUTH_OLD
    with (
        patch("agent.anthropic_credentials.resolve_anthropic_token", return_value=OAUTH_NEW),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent._anthropic_api_key == agent.api_key == OAUTH_NEW and agent._is_anthropic_oauth is True
    assert agent.context_compressor.api_key == OAUTH_NEW


def test_a_request_off_its_lease_warns_once_and_reports_the_real_credential(claude_code_login_on_disk, caplog):
    agent = _anthropic_agent(API_KEY)
    agent._credential_pool = _Pool(_entry("api-key-1", "api_key", API_KEY, "manual"),
                                   _entry("claude_code", "oauth", OAUTH_DISK, "claude_code"))
    agent._credential_pool_entry_id = "api-key-1"
    agent._anthropic_api_key = OAUTH_DISK  # what the old refresh did behind the lease's back
    with caplog.at_level(logging.WARNING, logger="agent.credential_identity"), \
            patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()):
        agent._create_request_anthropic_client(reason="a")
        agent._create_request_anthropic_client(reason="b")
    warnings = [r for r in caplog.records if "Credential mismatch" in r.getMessage()]
    assert len(warnings) == 1 and "claude_code (oauth)" in warnings[0].getMessage()
    assert "api-key-1 (api_key)" in warnings[0].getMessage()
    identity = credential_identity.agent_credential(agent)
    assert (identity["id"], identity["auth_type"], identity["mismatch"]) == ("claude_code", "oauth", True)
    assert identity["leased"]["id"] == "api-key-1"
    assert OAUTH_DISK not in json.dumps(identity) and API_KEY not in warnings[0].getMessage()


def test_a_static_key_replaced_by_an_unpooled_credential_is_a_mismatch(caplog):
    agent = SimpleNamespace(api_mode="anthropic_messages", _anthropic_api_key=OAUTH_DISK, api_key=OAUTH_DISK,
                            provider="anthropic", session_id="s",
                            _credential_pool=_Pool(_entry("api-key-1", "api_key", API_KEY, "manual")),
                            _credential_pool_entry_id="api-key-1")
    with caplog.at_level(logging.WARNING, logger="agent.credential_identity"):
        identity = credential_identity.check_dispatched_credential(agent)
    assert identity["source"] == "unpooled" and identity["auth_type"] == "oauth" and identity["mismatch"] is True
    assert any("outside the pool" in r.getMessage() for r in caplog.records)
    # A leased OAuth login refreshed outside the pool is the same grant: no mismatch.
    agent._credential_pool = _Pool(_entry("claude_code", "oauth", OAUTH_OLD, "claude_code"))
    agent._credential_pool_entry_id = "claude_code"
    assert credential_identity.check_dispatched_credential(agent)["id"] == "claude_code"
    assert "mismatch" not in credential_identity.check_dispatched_credential(agent)
