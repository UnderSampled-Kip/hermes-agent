"""/context's window is the one the conversation's native runtime reported, not Hermes' direct-API model metadata.

Matrix incident (2026-10-29): a Codex conversation on gpt-6.1-sol, whose rollout reports a 475,000-token usable
window, showed Hermes' direct-API 1,050,000 after a restart (no resident agent) because the window fell back to the
route's model metadata. The runtime's read-only ``compaction_readback`` already reports the usable window for the
model the conversation runs now; /context uses it, cold and warm, and says so when the runtime reported none. An
ordinary route keeps the metadata window."""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import agent_runtime
from agent.auto_compaction import CompactionReadback
from agent.native_runtime_host import NativeRuntime
from gateway.session import SessionEntry, build_session_key
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source, _stub_agent

MODEL, API_WINDOW, NATIVE_WINDOW, USED = "gpt-6.1-sol", 1_050_000, 475_000, 194_000


class _CodexLike(NativeRuntime):
    """Codex's readback shape: the usable window it reported for the bound thread, only for the model it ran."""
    name = api_mode = "window_native"
    display_name = "Example"
    session_attr = "_window_native_session"

    def eligible(self, provider, requested_provider=""):
        return False

    def compaction_readback(self, host):
        reported = host.binding_get("example_thread") and host.model == MODEL
        return CompactionReadback(window=NATIVE_WINDOW if reported else None, default=450_000,
                                  default_source="derived from the Example source rule")


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    agent_runtime.register_runtime(_CodexLike())


def _bindings(bound):
    db = MagicMock()
    db.get_session_model_config_value.side_effect = lambda sid, key: "thread-1" if bound and sid == "sess" else None
    return db


def _runner(*, api_mode="window_native", model=MODEL, bound=True):
    entry = SessionEntry(session_key=build_session_key(_make_source()), session_id="sess", created_at=datetime.now(),
                         updated_at=datetime.now(), platform=_make_source().platform, chat_type="dm")
    entry.last_prompt_tokens = USED
    runner = _make_runner(entry)
    runner._session_db._db = _bindings(bound)
    runner._session_db._db.get_session.return_value = {"model": model}
    runner._session_db._db.get_session_title.return_value = None
    route = {"api_mode": api_mode, "provider": "openai", "base_url": "https://api.openai.com/v1"}
    runner._resolve_session_agent_runtime = lambda source=None, session_key=None: (model, route)
    return runner, entry


async def _context(runner):
    metadata = SimpleNamespace(model=MODEL, context_length=API_WINDOW, context_source="catalog")  # the direct-API window Hermes knows
    with patch("gateway.run._resolve_gateway_model_context", return_value=metadata), \
            patch("agent.model_metadata.get_model_context_length", return_value=API_WINDOW):
        return await runner._handle_context_command(_make_event("/context"))


@pytest.mark.asyncio
async def test_cold_native_conversation_shows_the_runtime_reported_window():
    runner, _ = _runner()
    result = await _context(runner)
    assert "Window: 475,000 tokens (usable)" in result
    assert "In use: 194,000 / 475,000 (41%)" in result
    assert "1,050,000" not in result


@pytest.mark.asyncio
async def test_warm_native_agent_shows_the_runtime_reported_window_over_its_compressor_metadata():
    runner, entry = _runner()
    agent = _stub_agent(api_mode="window_native", model=MODEL, provider="openai", session_id="sess",
                        _session_db=_bindings(True))
    agent.context_compressor.context_length, agent.context_compressor.last_prompt_tokens = API_WINDOW, USED
    runner._running_agents[entry.session_key] = agent
    with patch("agent.context_breakdown.compute_session_context_breakdown", return_value=None):
        result = await _context(runner)
    assert "Window: 475,000 tokens (usable)" in result
    assert "In use: 194,000 / 475,000 (41%)" in result


@pytest.mark.asyncio
@pytest.mark.parametrize("model, bound", [(MODEL, False), ("gpt-6.1-other", True)])
async def test_native_window_not_reported_for_this_model_is_labelled_as_metadata(model, bound):
    """No native report yet, or one for another model: the metadata window is shown as such, never as native."""
    runner, _ = _runner(model=model, bound=bound)
    result = await _context(runner)
    assert "Window: 1,050,000 tokens (model default; Example hasn't reported its usable window yet)" in result
    assert "475,000" not in result


@pytest.mark.asyncio
async def test_direct_api_route_keeps_the_model_metadata_window():
    runner, _ = _runner(api_mode="codex_responses")
    result = await _context(runner)
    assert "Window: 1,050,000 tokens\n" in result
    assert "(usable)" not in result and "model default" not in result
