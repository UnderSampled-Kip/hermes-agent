"""Hermes `clarify` through a runtime's full native bridge.

Real: AIAgent construction with enabled_toolsets=["clarify"] + clarify_callback (the catalog is built from agent.tools, not seeded),
the bridge catalog builders, the bridge executors (`execute_tool` / `execute_dynamic_tool` -> real execute_tool_calls_sequential ->
real inline clarify executor -> clarify_tool), and the real approval.clarify_gateway waiter. Test-owned: the callback itself, which follows
the Runs callback contract (register -> wait_for_response -> {answers, outcome}); the Runs HTTP callback is covered in
tests/gateway/test_api_server_runs.py. No model call, no native SDK/app-server process, no cloud: native AskUserQuestion /
requestUserInput behavior is NOT tested here.

A runtime plugin's suite subclasses ``ClarifyBridge`` as ``Test...``, naming its route and bridge."""
import json
import threading
import time

import pytest

from approval import clarify_gateway

SK = "native-bridge-run"


def _make_callback(timeout, log):
    def callback(questions):
        log.append(questions)
        entry = questions[0]
        rid = "clarify_" + "%032x" % (len(log) + 7)
        clarify_gateway.register(clarify_id=rid, session_key=SK, question=entry["question"], choices=None, multi_select=False)
        log.append(("request_id", rid))
        response = clarify_gateway.wait_for_response(rid, timeout=timeout)
        if response == clarify_gateway.CANCELLED:
            return {"answers": {}, "outcome": "cancelled"}
        if not response:
            return {"answers": {}, "outcome": "timed_out", "notice": "[user did not respond]"}
        return {"answers": {str(entry.get("qid") or ""): response}, "outcome": "submitted"}
    return callback


@pytest.fixture
def agent_factory(tmp_path):
    from hermes_state import SessionDB
    from run_agent import AIAgent
    made = []

    def make(callback, provider, api_mode, sid):
        db = SessionDB(tmp_path / f"{sid}.db")
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider=provider, api_mode=api_mode,
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["clarify"],
                        clarify_callback=callback, session_db=db, session_id=sid)
        agent._spawn_background_review = lambda **kw: None
        agent._ensure_db_session()
        made.append((agent, db))
        return agent
    yield make
    for agent, db in made:
        agent.close(); db.close()


class ClarifyBridge:
    name: str  # also the call id's suffix
    provider: str
    api_mode: str
    text_item: str  # the bridge's text content part
    keeps_call_id = False  # the native call id is the committed row's

    def catalog(self, agent):
        raise NotImplementedError

    def run(self, agent, call_id):
        """The clarify call through the bridge: ``text``, ``success``, ``item_types``, ``tool_call_ids``, ``fatal``."""
        raise NotImplementedError

    def _drive(self, agent_factory, *, timeout, action):
        log = []
        agent = agent_factory(_make_callback(timeout, log), self.provider, self.api_mode, self.name + "-sess")
        box = {}
        thread = threading.Thread(target=lambda: box.update(self.run(agent, "call-" + self.name)))
        thread.start()
        end = time.time() + 5
        while time.time() < end and not any(isinstance(x, tuple) for x in log):
            time.sleep(0.02)
        rid = next((x[1] for x in log if isinstance(x, tuple)), None)
        pending_during = clarify_gateway.get_pending(rid) if rid else None
        if action:
            action(rid)
        thread.join(10)
        assert not thread.is_alive()
        return agent, log, rid, pending_during, box

    def test_catalog_built_from_the_agent_exposes_the_real_clarify_tool(self, agent_factory):
        agent = agent_factory(lambda q: {"answers": {}, "outcome": "cancelled"}, self.provider, self.api_mode, self.name + "-cat")
        tools, names, _fp = self.catalog(agent)
        assert names.get("hermes_clarify") == "clarify" and "clarify" in agent.valid_tool_names
        entry = next(t for t in tools if t["name"] == "hermes_clarify")
        assert "questions" in entry["inputSchema"]["properties"] and entry["inputSchema"]["required"] == ["questions"]


    def test_fresh_correlated_answer_returns_submitted_through_the_native_result_shape(self, agent_factory):
        answer = "ANS-" + self.name + "-fresh"
        _agent, log, rid, pending, box = self._drive(agent_factory, timeout=5,
                                               action=lambda r: clarify_gateway.resolve_gateway_clarify(r, answer))
        assert pending is not None and pending.question == "which synthetic color?" and pending.session_key == SK
        payload = json.loads(box["text"])
        assert payload["outcome"] == "submitted" and payload["responses"][0]["user_response"] == answer
        assert box["success"] is True and box["item_types"] == {self.text_item}
        assert box["tool_call_ids"] and all(box["tool_call_ids"]) and not box["fatal"]
        assert not self.keeps_call_id or box["tool_call_ids"] == ["call-" + self.name]  # the native id survives on the committed row
        assert sum(1 for x in log if isinstance(x, tuple)) == 1  # one waiter, no retry
        assert clarify_gateway.get_pending(rid) is None  # single use


    def test_timeout_is_timed_out_without_a_default_answer_or_retry(self, agent_factory):
        _agent, log, rid, _pending, box = self._drive(agent_factory, timeout=0.3, action=None)
        payload = json.loads(box["text"])
        assert payload["outcome"] == "timed_out" and payload["responses"][0]["user_response"] in (None, "")
        assert payload["responses"][0]["status"] != "answered"
        assert sum(1 for x in log if isinstance(x, tuple)) == 1
        assert clarify_gateway.resolve_gateway_clarify(rid, "late") is False  # a late answer cannot resurrect it


    def test_cancel_is_cancelled_not_defaulted(self, agent_factory):
        _agent, log, _rid, _pending, box = self._drive(agent_factory, timeout=5, action=lambda r: clarify_gateway.clear_session(SK))
        payload = json.loads(box["text"])
        assert payload["outcome"] == "cancelled" and payload["responses"][0]["status"] != "answered"
        assert sum(1 for x in log if isinstance(x, tuple)) == 1
