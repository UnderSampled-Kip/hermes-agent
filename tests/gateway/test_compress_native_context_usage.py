"""/context after a manual native /compress shows the compacted size, not the size before it.

Matrix incident (2026-10-29): a Codex conversation compacted from ~264k to ~75k tokens, but /context still showed
264,127 in use until the next turn. Idle eviction had left no cached agent, so /compress ran on a temporary agent that
was discarded with the compaction's usage, and the gateway's stored ``last_prompt_tokens`` (what /context reads with
no resident agent) was never updated. Codex reports the compacted size as the compaction turn's ``totalTokens`` with
``inputTokens`` 0, so ordinary prompt buckets would read 0.

A runtime now reports the size of its context after a compaction as the outcome's ``context_tokens``. /compress stores
it, warm or cold; with none reported (Claude Code reports none), /context says the size is unknown until the next turn
instead of the stale figure or an estimate of the uncompacted Hermes transcript. Failed or refused attempts leave the
stored figure alone. Real AIAgent + SessionDB + gateway handlers with a registered probe runtime; no network.
"""
import asyncio
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import agent_runtime
from agent.auto_compaction import CompactionReadback
from agent.native_runtime_host import NativeRuntime
from gateway.session import SessionEntry, build_session_key
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source

MODE, MODEL, SID = "usage_probe", "probe-model", "sess-usage"
WINDOW, BEFORE, AFTER, NEXT_TURN = 475_000, 264_127, 74_981, 99_021
# Codex's compaction turn usage (thread/tokenUsage/updated ``last``) in the plugin's canonical buckets.
CODEX_COMPACTION_USAGE = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                          "reasoning_tokens": 0, "total_tokens": AFTER, "raw": {"inputTokens": 0, "totalTokens": AFTER}}


class _Probe(NativeRuntime):
    name = api_mode = MODE
    display_name = "Probe"
    session_attr = "_usage_probe_session"
    outcome: dict = {}

    def eligible(self, provider, requested_provider=""):
        return False

    def run_native_turn(self, host, **turn):
        raise AssertionError("no turn in these tests")

    def compact_native(self, host, messages, task_id):
        return lambda: SimpleNamespace(**{"error": None, "interrupted": False, "compacted": True,
                                           "no_op_reason": None, **type(self).outcome})

    def compaction_readback(self, host):
        return CompactionReadback(window=WINDOW, default=450_000, default_source="derived Probe default")


@pytest.fixture(autouse=True)
def probe(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    agent_runtime.register_runtime(_Probe())
    _Probe.outcome = {}
    yield _Probe


@pytest.fixture
def db(tmp_path):
    from hermes_state import SessionDB
    db = SessionDB(Path(tmp_path) / "state.db")
    db.create_session(SID, "matrix")
    for role, text in (("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d")):
        db.append_message(SID, role, text)
    yield db
    db.close()


def _agent(db):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=MODE, model=MODEL,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], session_db=db,
                    session_id=SID)
    agent._spawn_background_review = lambda **kw: None
    agent.compression_checkpoint_required = False
    agent.context_compressor.context_length = WINDOW
    return agent


def _runner(db, *, warm=None, used=BEFORE):
    """The gateway as /compress and /context see it: the stored figure ``used``; ``warm``: a cached agent."""
    entry = SessionEntry(session_key=build_session_key(_make_source()), session_id=SID, created_at=datetime.now(),
                         updated_at=datetime.now(), platform=_make_source().platform, chat_type="dm")
    entry.last_prompt_tokens = used
    runner = _make_runner(entry)
    runner.session_store.load_transcript.return_value = db.get_messages(SID)
    runner.session_store.lookup_by_session_key.side_effect = lambda key: entry if key == entry.session_key else None
    runner.session_store.update_session.side_effect = lambda key, last_prompt_tokens=None, **kw: (
        setattr(entry, "last_prompt_tokens", last_prompt_tokens) if last_prompt_tokens is not None else None)
    runner._session_db._db.get_session.return_value = {"model": MODEL}
    runner._session_db._db.get_session_model_config_value.side_effect = lambda sid, key: None
    route = {"api_mode": MODE, "provider": "openai", "api_key": "stub", "base_url": "https://stub.invalid"}
    runner._resolve_session_agent_runtime = lambda source=None, session_key=None, **kw: (MODEL, dict(route))
    runner._agent_cache = {entry.session_key: (warm, 0.0)} if warm is not None else {}
    runner.temporary = []

    async def build(session_id, model, runtime_kwargs):
        agent = _agent(db)
        agent.context_compressor.last_prompt_tokens = 0  # a fresh agent has read no usage
        runner.temporary.append(agent)
        return agent

    async def cleanup(agent, **kw):
        agent.close()

    async def in_executor(fn):
        return await asyncio.get_running_loop().run_in_executor(None, fn)
    runner._build_manual_compression_agent = build
    runner._cleanup_agent_resources_off_loop = cleanup
    runner._run_in_executor_with_context = in_executor
    return runner, entry


async def _command(runner, text):
    if text.startswith("/compress"):
        return await runner._handle_compress_command(_make_event(text))
    with patch("agent.context_breakdown.compute_session_context_breakdown", return_value=None):
        return await runner._handle_context_command(_make_event(text))


def _in_use(reply):
    """The occupancy line, without the ``~`` a resident compressor's estimate marker adds."""
    return next((line.replace("~", "") for line in reply.splitlines() if line.startswith("In use")), None)


@pytest.mark.asyncio
async def test_cold_compress_stores_the_compacted_size_the_runtime_reported(db, probe):
    probe.outcome = {"compaction_usage": CODEX_COMPACTION_USAGE, "context_tokens": AFTER, "context_window": WINDOW}
    runner, entry = _runner(db)
    assert _in_use(await _command(runner, "/context")) == "In use: 264,127 / 475,000 (56%)"

    reply = await _command(runner, "/compress")
    assert runner.temporary, "an idle conversation compacts on a temporary agent"
    assert entry.last_prompt_tokens == AFTER
    assert "74,981" in reply, reply
    assert _in_use(await _command(runner, "/context")) == "In use: 74,981 / 475,000 (16%)"

    entry.last_prompt_tokens = NEXT_TURN  # the next turn's own usage replaces it (run_turn_persistence)
    assert _in_use(await _command(runner, "/context")) == "In use: 99,021 / 475,000 (21%)"


@pytest.mark.asyncio
async def test_warm_compress_updates_the_resident_agent_and_the_stored_size(db, probe):
    probe.outcome = {"compaction_usage": CODEX_COMPACTION_USAGE, "context_tokens": AFTER, "context_window": WINDOW}
    agent = _agent(db)
    agent.context_compressor.last_prompt_tokens = BEFORE
    runner, entry = _runner(db, warm=agent)
    try:
        await _command(runner, "/compress")
        assert not runner.temporary
        assert agent.context_compressor.last_prompt_tokens == AFTER  # not the compaction's 0 input tokens
        assert entry.last_prompt_tokens == AFTER
        context = await _command(runner, "/context")
        assert _in_use(context) == "In use: 74,981 / 475,000 (16%)", context
    finally:
        agent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("outcome", [{}, {"compaction_usage": None}, {"compaction_usage": CODEX_COMPACTION_USAGE}])
async def test_compaction_without_a_reported_size_shows_unknown_until_the_next_turn(db, probe, warm, outcome):
    """Claude Code reports no size; a runtime that reports usage without ``context_tokens`` is not read as one."""
    probe.outcome = outcome
    agent = _agent(db) if warm else None
    if agent is not None:
        agent.context_compressor.last_prompt_tokens = BEFORE
    runner, entry = _runner(db, warm=agent)
    try:
        reply = await _command(runner, "/compress")
        assert reply.startswith("🗜️"), reply
        context = await _command(runner, "/context")
        assert "264,127" not in context and "Estimated" not in context, context
        assert "In use: unknown until the next turn" in context, context
        assert "Window: 475,000 tokens" in context
        entry.last_prompt_tokens = NEXT_TURN
        if agent is not None:
            agent.context_compressor.last_prompt_tokens = NEXT_TURN
        assert _in_use(await _command(runner, "/context")) == "In use: 99,021 / 475,000 (21%)"
    finally:
        if agent is not None:
            agent.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [{"error": "capacity"}, {"interrupted": True}, {"compacted": False}])
async def test_failed_compaction_keeps_the_stored_size(db, probe, outcome):
    probe.outcome = {"context_tokens": AFTER, **outcome}
    runner, entry = _runner(db)
    reply = await _command(runner, "/compress")
    assert reply.startswith(("⚠️ Probe couldn't compact", "ℹ️ Probe did not compact")), reply
    assert entry.last_prompt_tokens == BEFORE, reply
    assert _in_use(await _command(runner, "/context")) == "In use: 264,127 / 475,000 (56%)"


@pytest.mark.asyncio
async def test_refused_compaction_keeps_the_stored_size(db, probe):
    probe.outcome = {"context_tokens": AFTER}
    runner, entry = _runner(db)
    runner._running_agents[entry.session_key] = object()  # a turn is running
    assert "still running" in await _command(runner, "/compress")
    assert entry.last_prompt_tokens == BEFORE


@pytest.mark.asyncio
async def test_a_conversation_moved_to_another_session_keeps_its_own_size(db, probe):
    """/new during the compaction: the reported size belongs to the old session, not the new one."""
    probe.outcome = {"context_tokens": AFTER}
    runner, entry = _runner(db)
    moved = SessionEntry(session_key=entry.session_key, session_id="sess-new", created_at=datetime.now(),
                         updated_at=datetime.now(), platform=entry.platform, chat_type="dm")
    runner.session_store.lookup_by_session_key.side_effect = lambda key: moved
    await _command(runner, "/compress")
    assert entry.last_prompt_tokens == BEFORE


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True])
async def test_a_lower_bound_is_reported_as_one_and_the_size_stays_unknown(db, probe, warm):
    """A runtime that could only count part of its context (Claude Code's boundary ``post_tokens``: the compacted
    messages, without the system prompt and tools) reports ``context_tokens_at_least``. /compress says "at least";
    it is never stored or shown as the size, so /context stays unknown until the next turn."""
    probe.outcome = {"context_tokens_at_least": 1_401}
    agent = _agent(db) if warm else None
    if agent is not None:
        agent.context_compressor.last_prompt_tokens = BEFORE
    runner, entry = _runner(db, warm=agent)
    try:
        reply = await _command(runner, "/compress")
        assert reply == ("🗜️ Probe compacted this conversation. Context is now at least 1,401 tokens; the exact size "
                         "shows after the next turn."), reply
        assert entry.last_prompt_tokens == -1
        if agent is not None:
            assert agent._native_compaction_outcome.context_tokens_at_least == 1_401
            assert agent.context_compressor.last_prompt_tokens != 1_401
        context = await _command(runner, "/context")
        assert "In use: unknown until the next turn" in context and "1,401" not in context, context
    finally:
        if agent is not None:
            agent.close()


@pytest.mark.asyncio
async def test_a_reported_size_wins_over_a_lower_bound(db, probe):
    probe.outcome = {"context_tokens": AFTER, "context_tokens_at_least": 1_401}
    runner, entry = _runner(db)
    reply = await _command(runner, "/compress")
    assert reply == "🗜️ Probe compacted this conversation. Context is now ~74,981 tokens.", reply
    assert entry.last_prompt_tokens == AFTER
