"""``pre_llm_call`` may ask for turn-start compaction (``{"compact": True | {"reason", "min_tokens"}}``): collected
alongside context, first request wins, an automatic trigger with its own name (``plugin_request``)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import shell_hooks
from agent import turn_context_compaction as tcc
from agent.turn_context import _collect_pre_llm_call_context, _compaction_request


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


def test_a_turn_forwards_the_first_compact_request_to_turn_start_compaction(provider_url, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    from hermes_state import SessionDB
    from run_agent import AIAgent

    calls: dict[str, list] = {}

    def hooks(name, **kw):
        calls.setdefault(name, []).append(kw)
        if name == "pre_llm_call":
            return [{"context": "CTX", "compact": {"reason": "quota 85%", "min_tokens": 5}},
                    {"compact": {"reason": "second"}}]
        return []

    requested = []
    real = tcc._requested_compaction

    def spy(agent, out, system_message, user_message, task_id, request):
        requested.append(request)
        return False

    db = SessionDB(db_path=tmp_path / "state.db")
    try:
        agent = AIAgent(
            api_key="test-key", base_url=provider_url, provider="openai-compat", model="test-model",
            max_iterations=2, enabled_toolsets=[], quiet_mode=True, skip_context_files=True, skip_memory=True,
            save_trajectories=False, platform="cli", session_db=db, session_id="s-route",
        )
        with patch("hermes_cli.plugins.invoke_hook", side_effect=hooks), \
                patch("hermes_cli.plugins.has_hook", return_value=True), \
                patch.object(tcc, "_requested_compaction", side_effect=spy):
            result = agent.run_conversation("hello", conversation_history=[], task_id="t")
    finally:
        db.close()
    assert result["final_response"] == "OK"
    (pre,) = calls["pre_llm_call"]
    assert (pre["provider"], pre["base_url"], pre["runtime"]) == ("openai-compat", provider_url, "default")
    assert pre["api_mode"] and "credential" in pre and pre["credential"] is None  # no pool: not attributable
    assert requested == [{"reason": "quota 85%", "min_tokens": 5}]  # first request wins
    post = calls["post_api_request"][0]
    assert "credential" in post and post["credential"] is None
    assert real is tcc._requested_compaction


def test_compact_requests_are_collected_alongside_context_and_ignored_on_bad_values():
    agent = SimpleNamespace(session_id="s", model="m", platform="cli", _parent_session_id="", _user_id="",
                            provider="p", base_url="u", api_mode="chat_completions")
    results = [{"compact": True}, {"compact": "yes"}, {"context": "A", "compact": {"reason": " r ", "min_tokens": 0}},
               {"action": "block", "message": "stop", "compact": True}]
    compactions: list = []
    with patch("hermes_cli.lifecycle.invoke_hook", return_value=results):
        text = _collect_pre_llm_call_context(
            agent, effective_task_id="t", turn_id="u", original_user_message="hi", messages=[],
            conversation_history=[], blocks=[], compactions=compactions)
    assert text == "A"
    assert compactions == [{"reason": "", "min_tokens": None}, {"reason": "r", "min_tokens": None}]
    assert _compaction_request(False) is None and _compaction_request({"min_tokens": True})["min_tokens"] is None


def test_shell_hook_pre_llm_call_may_request_compaction():
    parsed = shell_hooks._parse_response("pre_llm_call", json.dumps({"context": "c", "compact": {"reason": "q"}}))
    assert parsed == {"context": "c", "compact": {"reason": "q"}}
    assert shell_hooks._parse_response("pre_llm_call", json.dumps({"compact": True})) == {"compact": True}
    blocked = shell_hooks._parse_response("pre_llm_call", json.dumps({"decision": "block", "reason": "x",
                                                                      "compact": True}))
    assert blocked["action"] == "block" and "compact" not in blocked


# ---------------------------------------------------------------------------------------------------------------
# Turn-start requested compaction
# ---------------------------------------------------------------------------------------------------------------

def _compaction_agent(tokens=5_000, **kw):
    compressor = SimpleNamespace(threshold_tokens=10_000, summary_target_ratio=0.2, protect_first_n=3,
                                 protect_last_n=3, context_length=100_000)
    agent = SimpleNamespace(
        compression_enabled=True, context_compressor=compressor, session_id="s1", model="m", api_mode="",
        _emit_status=MagicMock(), _compress_context=MagicMock(), _persist_user_message_idx=None,
        auto_compaction_policy=None, codex_app_server_auto_compaction=None,
    )
    for key, value in kw.items():
        setattr(agent, key, value)
    return agent


def _out(messages):
    return tcc.CompactionOutcome(messages=messages, active_system_prompt="sys", conversation_history=list(messages),
                                 current_turn_user_idx=len(messages) - 1)


@pytest.fixture()
def estimate(monkeypatch):
    from agent import turn_context

    box = {"tokens": 5_000}
    monkeypatch.setattr(turn_context, "_preflight_request_tokens", lambda agent, messages, prompt: box["tokens"])
    monkeypatch.setattr(tcc, "conversation_history_after_compression", lambda agent, messages, history=None: messages)
    monkeypatch.setattr(tcc, "_reanchor", lambda agent, messages, user_message: len(messages) - 1)
    return box


def test_requested_compaction_runs_above_the_floor_with_its_own_trigger(estimate):
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    compacted = [{"role": "user", "content": "summary"}, {"role": "user", "content": "c"}]
    agent = _compaction_agent()
    agent._compress_context.return_value = (compacted, "sys2")
    out = _out(msgs)
    assert tcc._requested_compaction(agent, out, "sys", "c", "t", {"reason": "quota 85%", "min_tokens": None})
    assert out.messages is compacted and out.compressed and out.active_system_prompt == "sys2"
    kwargs = agent._compress_context.call_args.kwargs
    assert kwargs["trigger"] == tcc.REQUESTED_COMPACTION_TRIGGER == "plugin_request"
    assert "force" not in kwargs  # automatic: cooldowns and breakers still apply
    assert "quota 85%" in agent._emit_status.call_args.args[0]


def test_requested_compaction_is_skipped_below_the_floor_or_when_compression_is_off(estimate):
    msgs = [{"role": "user", "content": "a"}]
    agent = _compaction_agent()
    estimate["tokens"] = 1_500  # default floor = 10_000 * 0.2 = 2_000
    assert not tcc._requested_compaction(agent, _out(msgs), "sys", "a", "t", {"reason": "", "min_tokens": None})
    estimate["tokens"] = 1_500
    assert not tcc._requested_compaction(agent, _out(msgs), "sys", "a", "t", {"reason": "", "min_tokens": 2_000})
    agent.compression_enabled = False
    estimate["tokens"] = 50_000
    assert not tcc._requested_compaction(agent, _out(msgs), "sys", "a", "t", {"reason": "", "min_tokens": None})
    agent._compress_context.assert_not_called()


def test_requested_compaction_counts_a_native_commit_with_an_unchanged_mirror(estimate):
    msgs = [{"role": "user", "content": "a"}]
    agent = _compaction_agent()

    def native(messages, system_message, **kw):
        agent._native_compaction_committed_preflight = True
        return messages, system_message

    agent._compress_context.side_effect = native
    out = _out(msgs)
    assert tcc._requested_compaction(agent, out, "sys", "a", "t", {"reason": "", "min_tokens": None})
    assert out.messages is msgs and out.compressed and agent._native_compaction_committed_preflight is False


def test_run_turn_start_compaction_skips_idle_after_a_requested_pass(monkeypatch):
    order = []
    monkeypatch.setattr(tcc, "_requested_compaction", lambda *a: order.append("requested") or True)
    monkeypatch.setattr(tcc, "_idle_compaction", lambda *a: order.append("idle"))
    monkeypatch.setattr(tcc, "_preflight_compression", lambda *a: order.append("preflight"))
    kw = dict(messages=[], system_message=None, active_system_prompt="s", conversation_history=None,
              current_turn_user_idx=0, user_message="", effective_task_id="t")
    agent = SimpleNamespace(compression_enabled=False)  # the cold-cache prune that ends the pass is off
    tcc.run_turn_start_compaction(agent, **kw, requested={"reason": "", "min_tokens": None})
    tcc.run_turn_start_compaction(agent, **kw)
    assert order == ["requested", "preflight", "idle", "preflight"]
