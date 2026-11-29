"""A conversation's working context is exported by the runtime that holds it, without touching the source."""
import argparse
import json

import pytest

from agent import agent_runtime
from agent.runtime_context import (ContextExport, ContextExportError, append_host_turns, export_session_context,
                                   imported_record, inherit_host_rows, inherited_through, render_context,
                                   restored_imported)

SID = "conversation"
CALL = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]


@pytest.fixture
def db(tmp_path):
    from hermes_state import SessionDB
    store = SessionDB(db_path=tmp_path / "state.db")
    store.create_session(SID, source="cli", model="old-model")
    yield store
    store.close()


def _compacted_conversation(db, later=0):
    """A Hermes-compacted conversation: summary, retained rows, a tool exchange, ``later`` turns, an unanswered request."""
    db.append_message(SID, "user", "Earlier work was compacted: deployment is prepared, not activated.",
                      _compressed_summary=True)
    db.append_message(SID, "user", "Keep the existing session.")
    db.append_message(SID, "assistant", None, tool_calls=CALL)
    db.append_message(SID, "tool", "exact evidence " * 400, tool_call_id="c1", tool_name="read_file")
    db.append_message(SID, "assistant", "The evidence is read.")
    for i in range(later):
        db.append_message(SID, "user" if i % 2 == 0 else "assistant", f"later turn {i} " + "x" * 400)
    db.append_message(SID, "user", "Now summarize the state.")


def _rows(db):
    return [(m.get("_row_id"), m.get("role"), m.get("content")) for m in db.get_resume_conversations(SID)[0]]


def test_hermes_export_is_its_active_summary_and_tail_and_changes_nothing(db):
    _compacted_conversation(db)
    before, revision = db.export_session(SID), db.conversation_revision(SID)
    export = export_session_context(db, SID)
    assert (export.runtime, export.fidelity) == ("default", "native_readable")
    assert export.messages[0]["_kind"] == "summary" and "not activated" in export.messages[0]["content"]
    assert [m["role"] for m in export.messages] == ["user", "user", "assistant", "tool", "assistant"]
    assert export.messages[3]["content"] == "exact evidence " * 400  # verbatim, not a 400-char preview
    assert export.current_request["content"] == "Now summarize the state."
    assert all(m.get("content") != "Now summarize the state." for m in export.messages)
    export.messages[3]["content"] = "changed export"
    assert db.export_session(SID) == before and db.conversation_revision(SID) == revision
    assert export_session_context(db, SID).messages[3]["content"] == "exact evidence " * 400


class _Recorded(agent_runtime.AgentRuntime):
    """An external runtime holding native context through a binding checkpoint."""
    name = api_mode = "recorded_native"

    def __init__(self):
        self.calls = []

    def eligible(self, provider, requested_provider=""):
        return False

    def context_checkpoint(self, model_config):
        return model_config.get("recorded_checkpoint")

    def export_context(self, source, *, allow_model=True):
        self.calls.append(allow_model)
        native = [{"role": "user", "content": "native summary", "_kind": "summary"},
                  {"role": "assistant", "content": "native answer"}]
        export = ContextExport(self.name, source.session_id, "native_readable", native, source.current_request,
                               native_id="native-1")
        return append_host_turns(export, source, self.context_checkpoint(source.model_config))


@pytest.fixture
def recorded(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    runtime = _Recorded()
    agent_runtime.register_runtime(runtime)
    return runtime


def test_source_is_the_runtime_with_the_newest_live_checkpoint_and_later_turns_replay_once(db, recorded):
    db.append_message(SID, "user", "seen natively")
    db.append_message(SID, "assistant", "native reply")
    checkpoint = _rows(db)[-1][0]
    db.append_message(SID, "user", "asked on another runtime")
    db.append_message(SID, "assistant", "answered on another runtime")
    db.append_message(SID, "user", "current request")
    # The profile default and the recorded route never pick the source; the checkpoint does.
    db.patch_session_model_config(SID, {"recorded_checkpoint": checkpoint,
                                        "gateway_runtime": {"provider": "openai", "api_mode": "chat_completions"}})
    before = db.export_session(SID)
    export = export_session_context(db, SID, allow_model=False)
    assert export.runtime == "recorded_native" and recorded.calls == [False]
    assert [m["content"] for m in export.messages] == [
        "native summary", "native answer", "asked on another runtime", "answered on another runtime"]
    assert [m.get("_kind") for m in export.messages[2:]] == ["host_turn", "host_turn"]
    assert export.current_request["content"] == "current request"
    assert db.export_session(SID) == before
    # A checkpoint Hermes compaction or a rewind removed is no evidence of native context: Hermes is the source.
    db.patch_session_model_config(SID, {"recorded_checkpoint": 10_000})
    assert export_session_context(db, SID).runtime == "default"
    with pytest.raises(ContextExportError):
        export_session_context(db, SID, runtime="nonexistent")


def test_unloaded_generation_is_refused_and_not_entered(db, recorded):
    db.append_message(SID, "user", "x")
    db.append_message(SID, "assistant", "y")
    db.patch_session_model_config(SID, {"recorded_checkpoint": _rows(db)[-1][0]})
    assert export_session_context(db, SID).runtime == "recorded_native"
    recorded.calls.clear()
    agent_runtime._retired.add(recorded)
    try:
        with pytest.raises(ContextExportError, match="unloaded or replaced"):
            export_session_context(db, SID)
    finally:
        agent_runtime._retired.discard(recorded)
    assert recorded.calls == []


def test_destination_budget_keeps_summary_and_tool_pairs_and_discloses_cuts(db):
    _compacted_conversation(db, later=30)
    export = export_session_context(db, SID)
    rendered = render_context(export, max_chars=4_000, tool_result_chars=50, recall_tool="session_search")
    assert "not activated" in rendered.text  # the summary is pinned
    assert "later turn 29" in rendered.text and "later turn 0 " not in rendered.text
    assert "read_file" not in rendered.text and "exact evidence" not in rendered.text  # dropped as one group
    assert "earlier item(s) of this context were left out" in rendered.text and f"session {SID}" in rendered.text
    assert "Now summarize the state." not in rendered.text  # the destination submits the request itself
    assert rendered.omitted_before is None  # the pinned summary precedes the gap: no row floor is provable
    tail = ContextExport("default", SID, "native_readable", export.messages[5:])  # the later turns only
    cut = render_context(tail, max_chars=4_000, tool_result_chars=50, recall_tool="session_search")
    delivered = [m for m in tail.messages if m["content"].strip() in cut.text]
    assert delivered and delivered[-1] is tail.messages[-1] and len(delivered) < len(tail.messages)
    assert cut.omitted_before == delivered[0]["_row_id"]
    assert f"message ids below {cut.omitted_before}" in cut.text
    whole = render_context(export, max_chars=1 << 30, tool_result_chars=50)
    assert "[TOOL RESULT]\n" + ("exact evidence " * 400)[:50] in whole.text and "cut to 50 characters" in whole.text
    assert whole.omitted_before is None


def test_a_source_that_left_older_hermes_rows_out_gets_a_floor_even_when_it_fits(db):
    _compacted_conversation(db, later=6)
    rows = [m for m in export_session_context(db, SID).messages if m.get("_kind") != "summary"][-4:]
    packet = ContextExport("codex_app_server", SID, "recovery_packet", rows, notices=["RECOVERY PACKET."],
                           omitted={"hermes_messages": 6})
    rendered = render_context(packet, max_chars=1 << 30, tool_result_chars=50, recall_tool="session_search")
    assert rendered.omitted_before == rows[0]["_row_id"]
    assert f"message ids below {rows[0]['_row_id']}" in rendered.text and "RECOVERY PACKET." in rendered.text
    native = ContextExport("other", SID, "native_readable", [{"role": "user", "content": "native"}, *rows],
                           omitted={"hermes_messages": 6})
    assert render_context(native, max_chars=1 << 30, tool_result_chars=50).omitted_before is None  # not provable


def test_what_a_destination_received_is_carried_exactly_by_its_own_export(db):
    _compacted_conversation(db, later=30)
    source = export_session_context(db, SID)
    source.fidelity, source.notices = "model_generated", ["The checkpoint was generated by the source model."]
    received = render_context(source, max_chars=4_000, tool_result_chars=50, recall_tool="session_search")
    tail = ContextExport("default", SID, "recovery_packet", source.messages[5:])
    floored = render_context(tail, max_chars=4_000, tool_result_chars=50).carried
    assert floored["omitted_before"] and floored["omitted_before"] == floored["messages"][0]["_row_id"]
    record = imported_record(received.carried, "native-b", SID)
    assert restored_imported(record, "native-c", SID) is None and restored_imported(record, "native-b", "x") is None
    with pytest.raises(ContextExportError, match="unreadable"):
        restored_imported({**record, "messages": "?"}, "native-b", SID)
    def own():
        return ContextExport("claude_code", SID, "native_readable", [{"role": "assistant", "content": "B's own turn."}])
    chained = inherit_host_rows(own(), None, 999, restored_imported(record, "native-b", SID))
    assert chained.fidelity == "model_generated" and chained.messages[-1]["content"] == "B's own turn."
    assert "The checkpoint was generated by the source model." in chained.notices  # the source's disclosure travels
    assert any("left out to fit when it was received" in n for n in chained.notices)
    again = render_context(chained, max_chars=1 << 30, tool_result_chars=50)
    body = received.text.split("\n\n", 2)[2]  # header, notices, then exactly what was delivered
    assert again.text.count(body) == 1 and "B's own turn." in again.text.split(body)[1]
    carried_floor = restored_imported(imported_record(floored, "n", SID), "n", SID)
    floored_again = render_context(inherit_host_rows(own(), None, None, carried_floor), max_chars=1 << 30,
                                   tool_result_chars=50, recall_tool="session_search")
    assert floored_again.omitted_before == floored["omitted_before"]  # recall still serves what B never received


def test_a_seeded_binding_without_its_recorded_boundary_is_no_export():
    assert inherited_through({"native_id": "n", "owner": SID, "before": None, "through": 9}, "n", SID) == 9
    assert inherited_through(None, "n", SID) is None  # never seeded
    assert inherited_through({"native_id": "n", "owner": SID, "through": 9}, "other", SID) is None  # another session's
    with pytest.raises(ContextExportError, match="seed boundary"):  # recorded before boundaries: seed from Hermes
        inherited_through({"native_id": "n", "owner": SID, "before": 7}, "n", SID)


def test_cli_prints_the_export_read_only(db, capsys):
    from hermes_cli.sessions_cmd import _cmd_context
    _compacted_conversation(db)
    before = db.export_session(SID)
    args = argparse.Namespace(session_id=SID[:6], runtime=None, no_model=True, json=True)
    assert _cmd_context(db, args) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["runtime"] == "default" and printed["fidelity"] == "native_readable"
    assert printed["current_request"]["content"] == "Now summarize the state."
    assert db.export_session(SID) == before
    args.json = False
    assert _cmd_context(db, args) == 0
    text = capsys.readouterr().out
    assert "[CONTEXT SUMMARY]" in text and "[CURRENT REQUEST — unanswered]\nNow summarize the state." in text
