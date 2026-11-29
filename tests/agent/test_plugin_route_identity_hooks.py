"""Spend and per-turn hooks carry a provider-agnostic route identity: ``credential`` (the non-secret pool identity a
call goes out on) on ``post_api_request`` / ``*_auxiliary_call`` / ``pre_llm_call``, and ``provider``, ``base_url``,
``api_mode``, ``runtime`` on ``pre_llm_call``."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import credential_identity


# ---------------------------------------------------------------------------------------------------------------
# Credential identity
# ---------------------------------------------------------------------------------------------------------------

def _entry(entry_id, label, auth_type, key, priority=0, source="manual"):
    return SimpleNamespace(id=entry_id, label=label, auth_type=auth_type, source=source, priority=priority,
                           runtime_api_key=key, access_token=key)


class _Pool:
    def __init__(self, *entries):
        self._entries = list(entries)

    def entries(self):
        return list(self._entries)

    def entry_id_for_api_key(self, hint=None):
        matches = [e for e in self._entries if e.runtime_api_key == hint]
        return matches[0].id if len(matches) == 1 else None


def test_agent_credential_is_the_tracked_entry_and_never_a_secret():
    pool = _Pool(_entry("k1", "api-key-1", "api_key", "sk-secret-1"),
                 _entry("o1", "me@example.com", "oauth", "oauth-secret", priority=1, source="claude_code"))
    agent = SimpleNamespace(_credential_pool=pool, _credential_pool_entry_id="o1", api_key="oauth-secret")
    identity = credential_identity.agent_credential(agent)
    assert identity == {"id": "o1", "label": "me@example.com", "auth_type": "oauth", "source": "claude_code",
                        "priority": 1}
    assert "secret" not in json.dumps(identity)


def test_agent_credential_falls_back_to_the_key_and_is_none_without_a_pool():
    pool = _Pool(_entry("k1", "api-key-1", "api_key", "sk-1"), _entry("k2", "api-key-2", "api_key", "sk-2"))
    agent = SimpleNamespace(_credential_pool=pool, _credential_pool_entry_id=None, api_key="sk-2")
    assert credential_identity.agent_credential(agent)["id"] == "k2"
    assert credential_identity.agent_credential(SimpleNamespace(api_key="sk-2")) is None
    agent.api_key = "sk-unknown"
    assert credential_identity.agent_credential(agent) is None


def test_client_credential_reads_the_persisted_pool_read_only(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    pool = [
        {"id": "k1", "label": "api-key-1", "auth_type": "api_key", "priority": 0, "source": "manual",
         "access_token": "sk-ant-api-key-one"},
        {"id": "o1", "label": "claude_code", "auth_type": "oauth", "priority": 1, "source": "claude_code",
         "access_token": "sk-ant-oat01-oauth-token"},
    ]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": pool}}))
    before = (home / "auth.json").read_bytes()
    credential_identity.clear_cache()
    try:
        api = credential_identity.client_credential("anthropic", SimpleNamespace(api_key="sk-ant-api-key-one"))
        oauth = credential_identity.client_credential(
            "anthropic", SimpleNamespace(api_key=None, auth_token="sk-ant-oat01-oauth-token"))
        assert (api["id"], api["auth_type"]) == ("k1", "api_key")
        assert (oauth["id"], oauth["auth_type"]) == ("o1", "oauth")
        assert credential_identity.client_credential("anthropic", SimpleNamespace(api_key="sk-other")) is None
        assert credential_identity.client_credential("anthropic", object()) is None
        assert (home / "auth.json").read_bytes() == before  # never selected, rotated or persisted
    finally:
        credential_identity.clear_cache()


def test_auxiliary_hooks_carry_the_client_credential(monkeypatch):
    from agent import auxiliary_hooks

    seen = {}
    monkeypatch.setattr(auxiliary_hooks, "_has_hook", lambda name: True)
    monkeypatch.setattr(auxiliary_hooks, "_fire", lambda name, **payload: seen.setdefault(name, payload))
    monkeypatch.setattr(credential_identity, "client_credential",
                        lambda provider, client: {"id": "k1", "label": "api-key-1", "auth_type": "api_key",
                                                  "source": "manual", "priority": 0})
    hooks = auxiliary_hooks.start_aux_call_hooks(
        aux_task="title_generation", metadata={}, client=SimpleNamespace(base_url="https://x", api_key="sk"),
        kwargs={"messages": []}, provider="anthropic", model="m", api_mode="anthropic_messages",
        streaming=False)
    auxiliary_hooks.finish_aux_call_hooks(hooks, error=RuntimeError("boom"))
    assert seen["pre_auxiliary_call"]["credential"]["id"] == "k1"
    assert seen["post_auxiliary_call"]["credential"]["id"] == "k1"


# ---------------------------------------------------------------------------------------------------------------
# pre_llm_call: route kwargs and the compact directive, through a real turn
# ---------------------------------------------------------------------------------------------------------------

class _Provider(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode())
        if req.get("stream") is True:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in (({"role": "assistant", "content": "OK"}, None), ({}, "stop")):
                chunk = {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({
            "id": "m", "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a, **kw):
        pass


@pytest.fixture()
def provider_url():
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_a_turn_passes_route_identity_to_pre_llm_call_and_post_api_request(provider_url, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from hermes_state import SessionDB
    from run_agent import AIAgent

    calls: dict[str, list] = {}

    def hooks(name, **kw):
        calls.setdefault(name, []).append(kw)
        return []

    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        agent = AIAgent(
            api_key="test-key", base_url=provider_url, provider="openai-compat", model="test-model",
            max_iterations=2, enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, platform="cli", session_db=db, session_id="s-route",
        )
        with patch("hermes_cli.plugins.invoke_hook", side_effect=hooks), \
                patch("hermes_cli.plugins.has_hook", return_value=True):
            result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    finally:
        db.close()
    assert result["final_response"] == "OK"
    (pre,) = calls["pre_llm_call"]
    assert (pre["provider"], pre["base_url"], pre["runtime"]) == ("openai-compat", provider_url, "default")
    assert pre["api_mode"] and "credential" in pre and pre["credential"] is None  # no pool: not attributable
    post = calls["post_api_request"][0]
    assert "credential" in post and post["credential"] is None
