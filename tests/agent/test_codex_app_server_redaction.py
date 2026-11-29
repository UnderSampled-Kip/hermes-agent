"""Native runtime rows reach state.db redacted, like the chat path (#43666).

``build_assistant_message`` masks ``content`` and the unsigned reasoning copies before a chat
completion row is stored; the native runtimes (Codex app-server, Claude Code) build their rows in
their projectors and flush them through ``_persist_projected_messages`` instead, so the same scrub
has to run there. Redaction off keeps every row verbatim.
"""

import sqlite3
from types import SimpleNamespace

import pytest

from agent.runtime_host_helpers import _persist_projected_messages
from hermes_state import SessionDB
from run_agent import AIAgent

_SECRET = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
_THOUGHT = f"I will use the token {_SECRET} to call the API."
_REPLY = f"Done. Your token is {_SECRET}."
_CALL = {"id": "exec_c1", "type": "function",
         "function": {"name": "exec_command", "arguments": '{"command": "gh auth status", "cwd": "/w"}'}}


def _turn(*rows: dict, final_text=None) -> SimpleNamespace:
    return SimpleNamespace(projected_messages=[dict(r) for r in rows], final_text=final_text, submitted_user_text=None)


def _tool_then_reply_turn() -> SimpleNamespace:
    return _turn(
        {"role": "assistant", "content": None, "reasoning": _THOUGHT, "tool_calls": [_CALL]},
        {"role": "tool", "tool_call_id": "exec_c1", "content": '{"exit_code": 0, "output": "ok"}'},
        {"role": "assistant", "content": _REPLY, "reasoning": _THOUGHT},
        final_text=_REPLY,
    )


def _agent(db) -> AIAgent:
    agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                    skip_context_files=True, skip_memory=True, session_db=db, session_id="s1")
    agent._session_db_created = True
    agent.tool_progress_callback = None
    return agent


def _run(tmp_path, turn, *, held=False) -> tuple[list[dict], list[tuple]]:
    db_path = tmp_path / "state.db"
    db = SessionDB(db_path)
    try:
        db.create_session(session_id="s1", source="cli", model="codex")
        agent = _agent(db)
        agent._hold_stream = held
        messages = [{"role": "user", "content": "check my token"}]
        agent._flush_messages_to_session_db(messages)  # turn-start flush owns the user row
        assert _persist_projected_messages(agent, turn, messages) is True
    finally:
        db.close()
    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT role, content, reasoning, tool_calls FROM messages ORDER BY id").fetchall()
    con.close()
    return messages, rows


def test_native_reasoning_and_content_persist_redacted(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True, raising=False)
    messages, rows = _run(tmp_path, _tool_then_reply_turn())

    assert [r[0] for r in rows] == ["user", "assistant", "tool", "assistant"]
    _user, tool_call_row, _tool, reply_row = rows
    assert tool_call_row[2] and _SECRET not in tool_call_row[2]  # reasoning stashed on the tool round
    assert reply_row[2] and _SECRET not in reply_row[2]
    assert reply_row[1] and _SECRET not in reply_row[1]
    assert "gh auth status" in tool_call_row[3]  # tool-call arguments stay verbatim (#43083)
    assert not any(_SECRET in str(field) for row in rows for field in row)
    # The in-memory history the agent keeps is the stored copy too.
    assert not any(_SECRET in str(m.get("content")) + str(m.get("reasoning")) for m in messages)


def test_redaction_off_keeps_native_rows_verbatim(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False, raising=False)
    _messages, rows = _run(tmp_path, _tool_then_reply_turn())

    _user, tool_call_row, _tool, reply_row = rows
    assert tool_call_row[2] == _THOUGHT
    assert reply_row[2] == _THOUGHT
    assert reply_row[1] == _REPLY


@pytest.mark.parametrize("held", [False, True])
def test_final_reply_with_a_secret_stays_the_visible_final_row(tmp_path, monkeypatch, held):
    """The scrub runs after the native output preparation, which finds the final row by its raw text: a held
    turn hides only the earlier commentary, never the (now masked) final answer."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True, raising=False)
    turn = _turn({"role": "assistant", "content": "Checking."}, {"role": "assistant", "content": _REPLY},
                 final_text=_REPLY)
    messages, _rows = _run(tmp_path, turn, held=held)

    commentary, final = [m for m in messages if m["role"] == "assistant"]
    assert _SECRET not in final["content"]
    assert "display_kind" not in final
    assert commentary.get("display_kind") == ("hidden" if held else None)
