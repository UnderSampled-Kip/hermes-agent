"""A session model lock pins model/provider/credentials/endpoint, not the execution runtime.

Real aiohttp session-chat routes -> ``_prepare_session_chat`` -> ``_run_agent`` -> ``_create_agent`` -> runtime
selection. Faked: the provider resolution (a synthetic Anthropic route whose profile default is the external
``claude_code`` runtime, no credential or endpoint is real) and ``AIAgent`` (records what it was built with).
"""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_state import SessionDB

LOCK = {"provider": "anthropic", "model": "claude-sonnet-5-5", "require_model_lock": True}
PINNED = {"provider": "anthropic", "model": "claude-sonnet-5-5",
          "api_key": "sk-synthetic-locked", "base_url": "https://anthropic.invalid"}


@pytest.fixture
def session_db(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def built(monkeypatch, session_db):
    """Adapter + route app; ``built.agents`` collects every agent the routes constructed."""
    state = type("Built", (), {})()
    state.agents = []

    class FakeAgent:
        session_prompt_tokens = session_completion_tokens = session_total_tokens = 0

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.session_id = kwargs["session_id"]
            self.provider, self.model = kwargs.get("provider") or "", kwargs.get("model") or ""
            state.agents.append(self)

        def run_conversation(self, user_message, conversation_history, task_id):
            return {"final_response": "ok", "session_id": self.session_id}

        def __getattr__(self, name):   # the routes only touch optional telemetry attributes on the agent
            return None

    monkeypatch.setattr("run_agent.AIAgent", FakeAgent)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "provider": "openrouter", "api_key": "sk-global", "base_url": "https://openrouter.invalid",
        "api_mode": "chat_completions"})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "global/model")
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("gateway.run.GatewayRunner._load_reasoning_config", staticmethod(lambda model="": {}))
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("gateway.run._current_max_iterations", lambda: 90)
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *_: set())
    # The locked provider's own resolution (what a request-selected provider goes through): the profile default
    # (runtime.agent) already stamped claude_code. Stubbed so no real credential is ever read.
    monkeypatch.setattr("gateway.platforms.api_server._resolve_request_runtime_agent_kwargs", lambda provider, target_model=None: {
        **PINNED, "provider": provider, "api_mode": "claude_code", "command": None, "args": [], "credential_pool": None})
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._session_db = session_db
    monkeypatch.setattr(adapter, "_resolve_route", lambda *_: None)
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    app.router.add_post("/api/sessions/{session_id}/chat/stream", adapter._handle_session_chat_stream)
    state.adapter, state.app = adapter, app
    return state


async def chat(built, session_db, session_id, suffix="/chat", **body):
    session_db.create_session(session_id, "api_server")
    async with TestClient(TestServer(built.app)) as client:
        response = await client.post(f"/api/sessions/{session_id}{suffix}", json={"message": "hi", **LOCK, **body})
        return response.status, await response.text()


@pytest.mark.asyncio
async def test_a_locked_session_refuses_a_runtime_its_locked_route_cannot_serve(built, session_db):
    """Registered but unservable (Codex over an Anthropic route): refused, never run on another runtime. (Every API
    endpoint surfaces this as a generic 500 today; the guarantee asserted is the refusal, not the status text.)"""
    status, _ = await chat(built, session_db, "unservable", runtime="codex_app_server")
    assert status >= 400 and built.agents == []
