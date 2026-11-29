"""This process's observed rows keep its cached agent; another process's writes still rebuild it.

2026-11-25: every spoken request of a call rebuilt the room session's agent ("Agent cache invalidated ... message_count
changed, possible cross-process write"): the call's lines were written in-process with
``SessionDB.append_observed_message``, which the coherence guard (#45966) cannot tell from another process's write.
Live, a rebuilt turn started a median 1.38 s after arrival against 0.69 s on a reused agent. The gateway's own API
(``append_observed_message``) now moves the cached count by exactly its insert. Pinned against the REAL SessionDB and the
guard's reuse condition, as ``test_agent_cache.TestAgentCacheMessageCountRebaseline`` does.
"""

import pytest

from tests.gateway.test_agent_cache import TestAgentCacheMessageCountRebaseline, _make_runner

KEY = "agent:main:matrix:dm:!room"
_reuses = TestAgentCacheMessageCountRebaseline._guard_would_reuse


@pytest.fixture
def setup(tmp_path):
    from hermes_state import AsyncSessionDB, SessionDB
    db = SessionDB(db_path=tmp_path / "sessions.db")
    db.create_session("s1", source="matrix")
    db.append_message("s1", role="user", content="call me")
    db.append_message("s1", role="assistant", content="Calling.")
    runner = _make_runner()
    runner._session_db = AsyncSessionDB(db)
    agent = object()
    with runner._agent_cache_lock:  # the agent as the turn cached it, with the count it saw
        runner._agent_cache[KEY] = (agent, "sig", db.get_session("s1")["message_count"], "s1")
    return runner, db, agent


async def _say(runner, utterance, role="user", text="hi Kip"):
    return await runner.append_observed_message(KEY, "s1", f"rtc:c1:{utterance}", role, text,
                                                {"origin": "spoken", "call_id": "c1"})


@pytest.mark.asyncio
async def test_the_old_direct_write_is_what_rebuilt_the_agent(setup):
    runner, db, _ = setup
    db.append_observed_message("s1", "rtc:c1:u1", "user", "hi Kip", {"origin": "spoken"})
    assert _reuses(runner, KEY, "s1") is False


@pytest.mark.asyncio
async def test_this_processs_observed_rows_keep_the_cached_agent(setup):
    runner, db, agent = setup
    await _say(runner, "u1")
    await _say(runner, "u2", "assistant", "Hi Alex!")
    await _say(runner, "u1")  # the same line again (a retried flush): no new row, nothing moves
    assert _reuses(runner, KEY, "s1") is True
    assert runner._agent_cache[KEY][0] is agent and runner._agent_cache[KEY][2] == db.get_session("s1")["message_count"]
    assert [m["role"] for m in db.get_messages_as_conversation("s1")][-2:] == ["user", "assistant"]  # roles as said


@pytest.mark.asyncio
async def test_another_processs_write_still_rebuilds_after_or_before_ours(setup):
    runner, db, _ = setup
    await _say(runner, "u1")
    db.append_message("s1", role="user", content="typed on the dashboard")  # another process, same session
    assert _reuses(runner, KEY, "s1") is False
    await _say(runner, "u2", "assistant", "Hi!")  # ours after it: the cache was already behind, so it stays behind
    assert _reuses(runner, KEY, "s1") is False


@pytest.mark.asyncio
async def test_a_snapshot_of_another_conversation_is_left_alone(setup):
    runner, db, agent = setup
    db.create_session("s2", source="matrix")
    with runner._agent_cache_lock:
        runner._agent_cache[KEY] = (agent, "sig", 0, "s2")
    await _say(runner, "u1")
    assert runner._agent_cache[KEY] == (agent, "sig", 0, "s2")
