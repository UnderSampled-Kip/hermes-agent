"""A worker's next turn on a real ``AIAgent``: the rebuild finds its conversation in the session row alone, on the ordinary
Hermes loop and on a native runtime, whose fake here keeps its id in the same binding the Claude and Codex plugins use."""
import json
import threading
import time
import uuid
from unittest.mock import patch

import pytest

from agent import agent_runtime
from agent.native_runtime_host import NativeRuntime
from agent.runtime_turn_result import turn_result
from tests.fixtures.storage_seed import seed_session
from tools.async_delegation import _DB_LOCK
from tools.delegate_worker import _transaction
from tools import async_delegation as ledger
from tools.delegate_tool import delegate_task
from tools.process_registry import process_registry


class Session:
    is_closed = False

    def __init__(self, native_id):
        self.native_id = native_id

    def pending_work(self):
        return ()

    def close(self):
        self.is_closed = True


class FakeNative(NativeRuntime):
    """Starts a native conversation once and resumes it from the binding, as both plugins do."""
    name = api_mode = "fake_resume"
    session_attr = "_fake_session"
    post_final_work = "runtime"
    turns: list = []

    def eligible(self, provider, requested_provider=""):
        return True

    def run_native_turn(self, host, *, user_message, original_user_message, messages, effective_task_id, **_):
        native_id = host.binding_get("fake_id") or f"native-{uuid.uuid4().hex[:6]}"
        host.session = Session(native_id)
        host.binding_patch({"fake_id": native_id})
        self.turns.append((native_id, user_message, len(messages)))
        answer = f"turn {len(self.turns)}"
        messages.append({"role": "assistant", "content": answer})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response=answer)


class Parent:
    _delegate_depth, _interrupt_requested = 0, False
    model, provider, base_url, api_key, api_mode = "m", "fake", "http://localhost/v1", "k", "chat_completions"
    enabled_toolsets, disabled_toolsets, valid_tool_names = ["file"], [], {"read_file"}
    prefill_messages, request_overrides = None, {}

    def __init__(self, db):
        self._session_db, self.persistence, self.session_id, self._active_children = db, db, "parent-r", []
        self._active_children_lock = threading.Lock()


def result():
    deadline = time.time() + 20
    while time.time() < deadline:
        if not process_registry.completion_queue.empty():
            evt = process_registry.completion_queue.get_nowait()
            if "results" in evt:
                return evt["results"][0]
        time.sleep(0.01)
    raise AssertionError("no result arrived")


@pytest.fixture
def world(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    agent_runtime.register_runtime(FakeNative())
    FakeNative.turns = []
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "parent-r", "cli")
    creds = {"provider": "fake", "base_url": "http://localhost/v1", "api_key": "k", "api_mode": "fake_resume", "model": "m"}
    with patch("tools.delegate_tool_config._load_config", return_value={"max_iterations": 3}), \
            patch("tools.delegate_tool_routes._resolve_delegation_credentials", return_value=creds), \
            patch("tools.delegate_tool._resolve_child_runtime", return_value={
                "model": "m", "provider": "fake", "base_url": "http://localhost/v1", "api_key": "k", "api_mode": "fake_resume"}), \
            patch("tools.delegate_tool_dispatch._resolve_async_wake_sid", return_value=""), \
            patch("tools.delegate_tool_dispatch._resolve_async_session_key", return_value=("agent:main:r", "")):
        yield Parent(db)
    ledger._reset_for_tests()
    db.close()


def test_a_native_worker_resumes_its_bound_session_after_a_restart_with_one_row_and_no_replay(world):
    sid = json.loads(delegate_task(tasks=[{"goal": "remember the codeword"}], background=True, parent_agent=world))["subagent_ids"][0]
    assert result()["summary"] == "turn 1"
    ledger._reset_for_tests()
    parent = Parent(world._session_db)
    with _DB_LOCK, _transaction() as conn:
        session_id = conn.execute("SELECT session_id FROM delegation_workers").fetchone()[0]
    answer = json.loads(delegate_task(action="message", subagent_id=sid, message="what was it?", background=True, parent_agent=parent))
    assert answer["started_turn"] is True, answer
    assert result()["summary"] == "turn 2"
    first, second = FakeNative.turns
    assert first[0] == second[0], "the same native conversation"
    assert second[1] == "what was it?", "only the new message"
    rows = [m.content for m in world._session_db.messages.read_conversation(session_id)]
    assert rows == ["remember the codeword", "turn 1", "what was it?", "turn 2"]
    assert world._session_db.sessions.get(session_id).ended_at is not None, "closed again: nothing is held"


def test_an_ordinary_hermes_worker_carries_on_from_its_saved_transcript(world):
    from tests.agent.test_run_agent import _mock_response
    from run_agent import AIAgent
    requests = []

    def model(self, api_kwargs, *_, **__):
        requests.append([m.get("content") for m in api_kwargs["messages"] if m.get("role") != "system"])
        return _mock_response(content=f"answer {len(requests)}")
    plain = {"model": "m", "provider": "custom", "base_url": "http://localhost/v1", "api_key": "k", "api_mode": "chat_completions"}
    with patch("tools.delegate_tool._resolve_child_runtime", return_value=plain), \
            patch("tools.delegate_tool_routes._resolve_delegation_credentials", return_value=plain), \
            patch.object(AIAgent, "_interruptible_api_call", model), patch.object(AIAgent, "_interruptible_streaming_api_call", model), \
            patch("agent.process_bootstrap.OpenAI"):
        sid = json.loads(delegate_task(tasks=[{"goal": "remember the codeword"}], background=True, parent_agent=world))["subagent_ids"][0]
        assert result()["summary"] == "answer 1"
        delegate_task(action="message", subagent_id=sid, message="what was it?", background=True, parent_agent=Parent(world._session_db))
        assert result()["summary"] == "answer 2"
    assert requests[-1] == ["remember the codeword", "answer 1", "what was it?"]
