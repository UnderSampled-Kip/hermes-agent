"""The background review reads a bounded window on a native-runtime conversation (2026-10-29, Matrix DM).

A native runtime (Claude Code, Codex) owns and compacts its working context; Hermes' transcript mirror only grows. The
review replayed that whole mirror (~6.9M tokens) to the review model, which failed "prompt is too long" and then ran a
compression summary call on its own copy. The review now reads what is new since its last review (else the last nudge
interval of user turns), under a hard token budget, led by the runtime's handoff summary; it skips cleanly when that
cannot fit, and its fork never compresses. An ordinary conversation keeps the full warm-cache replay.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import run_agent as run_agent_module
from agent import agent_runtime
from agent.model_metadata import estimate_messages_tokens_rough
from agent.native_runtime_host import NativeRuntime
from run_agent import AIAgent
from tests.agent.test_background_review import ImmediateThread, _bare_agent

BIG = "x" * 40_000  # ~10k tokens per tool result


class _Native(NativeRuntime):
    name = api_mode = "example_native"
    display_name = "Example"
    session_attr = "_example_session"

    def eligible(self, provider, requested_provider=""):
        return False


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    agent_runtime.register_runtime(_Native())


class _Compressor:
    context_length = 1_000_000

    def bind_session_state(self, **kwargs):
        pass


def _capture(monkeypatch):
    """Fake fork: records its constructor, the history it replays and its compression state; makes one API call."""
    runs = []

    class FakeReviewAgent:
        def __init__(self, **kwargs):
            self._session_messages = []
            self.context_compressor = _Compressor()
            self.session_api_calls = 0

        def run_conversation(self, **kwargs):
            runs.append(dict(history=kwargs["conversation_history"], compression=self.compression_enabled,
                             defer=getattr(self, "_review_defer_compaction_before_first_response", False)))
            self.session_api_calls = 1
            self._session_messages = list(kwargs["conversation_history"])

        def release_clients(self):
            pass

    monkeypatch.setattr(run_agent_module, "AIAgent", FakeReviewAgent)
    monkeypatch.setattr(run_agent_module.threading, "Thread", ImmediateThread)
    return runs


def _turns(n: int, start: int = 0) -> list[dict]:
    """``n`` native-route user turns, each with one large tool round-trip."""
    out = []
    for i in range(start, start + n):
        call = {"id": f"call-{i}", "type": "function", "function": {"name": "terminal", "arguments": '{"c": "ls"}'}}
        out += [{"role": "user", "content": f"request {i}"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": f"call-{i}", "content": BIG},
                {"role": "assistant", "content": f"answer {i}"}]
    return out


def _native_agent(**extra):
    agent = _bare_agent()
    agent.api_mode = "example_native"
    agent._memory_nudge_interval = 10
    for key, value in extra.items():
        setattr(agent, key, value)
    return agent


def _review(agent, messages, **kw):
    AIAgent._spawn_background_review(agent, messages_snapshot=messages, review_memory=True, **kw)


def _texts(history):
    return " ".join(str(m.get("content")) for m in history)


def test_native_review_reads_a_bounded_window_not_the_whole_transcript(monkeypatch, native):
    runs = _capture(monkeypatch)
    transcript = _turns(400)  # ~4M tokens of Hermes mirror
    assert estimate_messages_tokens_rough(transcript) > 3_000_000

    _review(_native_agent(), transcript)

    [run] = runs
    assert estimate_messages_tokens_rough(run["history"]) <= 60_000
    texts = _texts(run["history"])
    assert "request 399" in texts and "answer 399" in texts  # the newest turn, verbatim
    assert "request 389" not in texts  # older than the last 10 user turns
    assert "request 0" not in texts


def test_native_review_window_never_compresses(monkeypatch, native):
    runs = _capture(monkeypatch)
    _review(_native_agent(), _turns(30))
    [run] = runs
    assert run["compression"] is False and run["defer"] is False


def test_next_native_review_reads_only_what_is_new_since_the_last(monkeypatch, native):
    runs = _capture(monkeypatch)
    agent = _native_agent()
    first = _turns(40)
    _review(agent, first)
    second = first + _turns(2, start=40)
    _review(agent, second)

    texts = _texts(runs[1]["history"])
    assert "request 40" in texts and "answer 41" in texts
    assert "request 39" not in texts and "since the last review" in texts


def test_a_rewritten_transcript_falls_back_to_the_recent_turns(monkeypatch, native):
    runs = _capture(monkeypatch)
    agent = _native_agent(_background_review_watermark={"count": 8, "fp": "not-this-transcript"})
    _review(agent, _turns(40))
    texts = _texts(runs[0]["history"])
    assert "request 30" in texts and "request 29" not in texts and "last 10 user turn" in texts


def test_native_review_is_led_by_the_runtime_handoff_summary(monkeypatch, native):
    runs = _capture(monkeypatch)
    record = {"version": 1, "owner": "test-session", "native_id": "n1", "fidelity": "model_generated",
              "messages": [{"role": "user", "content": "## Goal\nSHIP THE HANDOFF", "_kind": "summary"},
                           {"role": "user", "content": "OLD RETAINED ROW", "_kind": "retained"}]}
    db = SimpleNamespace(get_session=lambda sid: {"model_config": json.dumps({"example_imported_context": record})},
                         record_auxiliary_usage=lambda *a, **k: None)
    _review(_native_agent(_session_db=db), _turns(40))
    texts = _texts(runs[0]["history"])
    assert "SHIP THE HANDOFF" in texts and "OLD RETAINED ROW" not in texts
    assert runs[0]["history"][0]["role"] == "user"


def test_native_review_skips_without_a_model_call_when_the_window_cannot_fit(monkeypatch, native):
    runs = _capture(monkeypatch)
    monkeypatch.setattr("agent.background_review._background_review_task_config",
                        lambda task_cfg=None: {"window_tokens": 50})
    _review(_native_agent(), _turns(5))
    assert runs == []


def test_ordinary_conversation_keeps_the_full_replay(monkeypatch):
    runs = _capture(monkeypatch)
    transcript = _turns(3)
    agent = _bare_agent()
    agent.context_compressor = _Compressor()
    _review(agent, transcript)
    [run] = runs
    assert run["history"] == transcript  # same messages, nothing clipped
    assert run["compression"] is True and run["defer"] is True  # the detached-fork behaviour, unchanged


def test_ordinary_conversation_over_its_window_gets_the_bounded_window(monkeypatch):
    runs = _capture(monkeypatch)
    agent = _bare_agent()
    agent.context_compressor = SimpleNamespace(context_length=200_000)
    _review(agent, _turns(40))  # ~400k tokens > its 200k window
    [run] = runs
    assert estimate_messages_tokens_rough(run["history"]) <= 60_000 and run["compression"] is False


# -- the real fork: an overflow on a window ends the review, it never summarizes --------------------------------------

def test_real_fork_overflow_on_a_window_makes_no_compression_call(monkeypatch, native):
    from unittest.mock import MagicMock, patch

    import agent.background_review as bg

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.get_model_context_length", return_value=256_000),
        patch("agent.context_compressor.get_model_context_length", return_value=256_000),
    ):
        parent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                         quiet_mode=True, skip_context_files=True, skip_memory=True, max_iterations=4)
    parent.api_mode = "example_native"
    parent._cached_system_prompt = "You are helpful."
    parent._memory_nudge_interval = 10
    compress_calls = []
    monkeypatch.setattr(AIAgent, "_compress_context",
                        lambda self, *a, **k: compress_calls.append(1) or (a[0] if a else []), raising=False)
    calls = []

    def overflow(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("Error code: 400 - prompt is too long: 6898936 tokens > 1000000 maximum")

    real_init = AIAgent.__init__

    def init(self, *a, **k):
        with (
            patch("agent.process_bootstrap.OpenAI"),
            patch("agent.model_metadata.get_model_context_length", return_value=256_000),
            patch("agent.context_compressor.get_model_context_length", return_value=256_000),
        ):
            real_init(self, *a, **k)
        self.client = MagicMock()
        self.client.chat.completions.create.side_effect = overflow
        self._disable_streaming = True

    monkeypatch.setattr(AIAgent, "__init__", init)
    monkeypatch.setattr(bg, "thread_scoped_silence", __import__("contextlib").nullcontext)
    bg._run_review_in_thread(parent, _turns(400), "review memory", task_cfg={})

    assert compress_calls == []
    assert calls and all(estimate_messages_tokens_rough(c["messages"]) < 80_000 for c in calls)
