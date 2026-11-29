"""A seeded native session recovers history its seed omitted, through the runtime's REAL bridge.

The cap on the seed (agent/runtime_history_seed.py, upstream e84f0a1c5b) leaves the OLD part of a long Hermes session out
of the external model's context, while Hermes' own live-lineage guards in ``session_search`` treat that same part as
"already in your context". Here a canonical Hermes transcript holds a fact in an omitted middle portion (outside the 32k
tail, outside the first-20/last-10 read preview), the runtime's own session constructor builds the seed, and the bridge's
executor runs the real ``session_search`` inline executor on the owning AIAgent / SessionDB. Test-owned: the SDK/app-server
wire only (no CLI, no provider, no cloud).

A runtime plugin's suite subclasses ``OmittedHistoryRecall`` as ``Test...``, naming its route and bridge."""
import json

import pytest

from agent.runtime_history_seed import omitted_history_floor

SID = "canonical-hermes-session"
FACT = "The vault passphrase is ZEPHYR-4471-QUARTZ."
LATE_FACT = "The late marker is LATERALPINE-88."
ROWS = 100
FACT_ROW = 30  # beyond the 20-message read head, far from the 10-message tail, and outside the 32k seed tail
LATE_ROW = 95


def recall_agent(db, *, toolsets, provider, api_mode, session_id=SID):
    from hermes_constants import get_hermes_home
    from run_agent import AIAgent
    (get_hermes_home() / "config.yaml").write_text("tools:\n  tool_search:\n    enabled: off\n", encoding="utf-8")
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider=provider, api_mode=api_mode,
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets,
                    session_db=db, session_id=session_id)
    agent._spawn_background_review = lambda **kw: None
    return agent


def transcript(db, *, toolsets, provider, api_mode, session_id=SID, before_rows=None):
    agent = recall_agent(db, toolsets=toolsets, provider=provider, api_mode=api_mode, session_id=session_id)
    agent._ensure_db_session()
    if before_rows:
        before_rows()
    for i in range(ROWS):
        text = {FACT_ROW: FACT, LATE_ROW: LATE_FACT}.get(i, f"filler turn {i}") + " " + ("lorem ipsum " * 75)
        db.append_message(session_id, "user" if i % 2 == 0 else "assistant", text)
    return agent


def history(db, session_id=SID):
    return [*db.get_messages_as_conversation(session_id), {"role": "user", "content": "What was the vault passphrase?"}]


def message_ids(db, *needles):
    rows = db.get_messages(SID)
    return [next(r["id"] for r in rows if needle in (r["content"] or "")) for needle in needles]


def read_preview(db, agent):
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS
    return INLINE_TOOL_EXECUTORS["session_search"](agent, {"session_id": SID}, None)


@pytest.fixture
def db(tmp_path):
    from hermes_state import SessionDB
    store = SessionDB(tmp_path / "state.db")
    yield store
    store.close()


class OmittedHistoryRecall:
    route: dict  # provider= and api_mode=

    def bridge(self, agent, messages, monkeypatch):
        """``(seed, call)``: the seed the runtime built, and ``call(call_id, **arguments)`` -> ``(ok, text)`` through its bridge."""
        raise NotImplementedError

    def test_omitted_fact_is_recovered_through_the_bridge_and_the_delivered_tail_stays_guarded(self, db, monkeypatch):
        agent = transcript(db, toolsets=["session_search"], **self.route)
        messages = history(db)
        fact_id, late_id = message_ids(db, "ZEPHYR", "LATERALPINE")
        from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS
        # Ordinary Hermes (no external session): the whole transcript is live context and the guard hides it.
        assert omitted_history_floor(agent) is None
        assert json.loads(INLINE_TOOL_EXECUTORS["session_search"](agent, {"query": "ZEPHYR"}, None))["results"] == []

        seed, call = self.bridge(agent, messages, monkeypatch)
        # The fact is in neither the seed nor the read preview (first 20 + last 10); the seed names what was cut and where it lives.
        assert "ZEPHYR" not in seed and "LATERALPINE" in seed
        assert "ZEPHYR" not in read_preview(db, agent)
        assert "PARTIAL HISTORY" in seed and f"canonical Hermes session id is {SID}" in seed and "hermes_session_search" in seed
        floor = omitted_history_floor(agent)
        assert fact_id < floor <= late_id and f"message ids below {floor}" in seed

        ok, text = call("find-fact", query="ZEPHYR")
        hit = json.loads(text)["results"][0]
        assert ok and hit["session_id"] == SID and hit["match_message_id"] == fact_id
        ok, text = call("read-fact", session_id=SID, around_message_id=hit["match_message_id"], window=2)
        window = json.loads(text)["messages"]
        assert ok and [m["content"].startswith(FACT) for m in window if m.get("anchor")] == [True]

        # What the runtime DID receive is still in its context: no discovery hit, and scroll rejects the anchor.
        ok, text = call("late-find", query="LATERALPINE")
        assert ok and json.loads(text)["results"] == []
        ok, text = call("late-scroll", session_id=SID, around_message_id=late_id)
        assert not ok and "already in your active context" in text


    def test_boundary_is_host_owned_and_opens_only_the_agents_own_session(self, db, monkeypatch):
        def live_child():
            db.create_session("delegation-child", "cli", parent_session_id=SID)
            db.append_message("delegation-child", "user", "The child note is CHILDFACT-OWL.")

        agent = transcript(db, toolsets=["session_search"], before_rows=live_child, **self.route)
        _seed, call = self.bridge(agent, history(db), monkeypatch)
        assert omitted_history_floor(agent) > max(r["id"] for r in db.get_messages("delegation-child"))
        # The child's row sits below the boundary but belongs to another (live) session: still not recall material.
        ok, text = call("child", query="CHILDFACT")
        assert ok and json.loads(text)["results"] == []
        # A tool argument cannot move the boundary.
        ok, text = call("widen", query="LATERALPINE", omitted_before_message_id=10_000)
        assert ok and json.loads(text)["results"] == []


    def test_unselected_recall_is_not_advertised_and_stays_unreachable(self, db, monkeypatch):
        agent = transcript(db, toolsets=["memory"], **self.route)
        seed, call = self.bridge(agent, history(db), monkeypatch)
        assert "PARTIAL HISTORY" in seed and "recall is not available" in seed and "hermes_session_search" not in seed
        assert omitted_history_floor(agent) is None
        ok, text = call("denied", query="ZEPHYR")
        assert not ok and "not enabled" in text
