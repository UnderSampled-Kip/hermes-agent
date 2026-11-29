"""HermesRuntime owns ordinary Hermes execution behind the same dispatch as native runtimes.

Real ``AIAgent.run_conversation`` dispatch and the real Hermes model/tool loop; the provider is a fake SDK client
(``agent.process_bootstrap.OpenAI`` patched, so the real client-construction path runs up to the SDK constructor) and
native runtimes are a synthetic runtime registered through the public contract (Codex app-server's and Claude Code's
cases run in their plugin suites). No network, no native process."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import agent_runtime as nr
from agent.runtime_turn_result import turn_result


def _response(content="", tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
        finish_reason="tool_calls" if tool_calls else "stop")], model="m1", usage=None)


def _todo_call():
    return [SimpleNamespace(id="call_1", type="function", function=SimpleNamespace(
        name="todo_list", arguments=json.dumps({"todos": [{"id": "1", "content": "probe", "status": "pending"}]})))]


sdk_respond = []  # responder installed on clients built after a test registers one (cleared per test)


@pytest.fixture
def sdk():
    """Every Hermes primary-client construction yields one fake SDK client; ``built`` records each."""
    built = []

    def construct(**kwargs):
        client = MagicMock(name="fake-openai-client")
        for respond in sdk_respond:
            client.chat.completions.create.side_effect = respond
        built.append((kwargs, client))
        return client

    with patch("agent.process_bootstrap.OpenAI", side_effect=construct), \
            patch("agent.model_metadata.fetch_model_metadata", return_value={}):
        yield built
    sdk_respond.clear()


def _agent(api_mode, provider="openai", toolsets=()):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub-key-0123456789", base_url="https://stub.invalid/v1", provider=provider,
                    api_mode=api_mode, model="m1", quiet_mode=True, skip_context_files=True, skip_memory=True,
                    enabled_toolsets=list(toolsets), max_iterations=4)
    agent._spawn_background_review = lambda **kw: None
    agent._cached_system_prompt = "You are a test agent."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


@pytest.fixture
def observed_hermes(monkeypatch):
    """Record each HermesRuntime.run_turn entry and whether the model is called inside it (actual dispatch)."""
    runtime = nr.get_runtime(nr.DEFAULT_RUNTIME)
    original = runtime.run_turn
    log = SimpleNamespace(entries=[], inside=False)

    def run_turn(agent, **turn):
        log.entries.append(turn)
        log.inside = True
        try:
            return original(agent, **turn)
        finally:
            log.inside = False

    monkeypatch.setattr(runtime, "run_turn", run_turn)
    return log


def _no_host_callables(turn):
    return [name for name, value in turn.items() if callable(value)]


def test_ordinary_turn_iterates_model_and_tools_inside_hermes_runtime_from_turn_data(sdk, observed_hermes):
    agent = _agent("chat_completions", toolsets=["todo"])
    (_, client), = sdk
    calls_inside = []

    def create(**kwargs):
        calls_inside.append(observed_hermes.inside)
        return _response(tool_calls=_todo_call()) if len(calls_inside) == 1 else _response("all done")

    client.chat.completions.create.side_effect = create
    result = agent.run_conversation("plan one thing")

    assert result["final_response"] == "all done" and result["completed"] is True
    assert result["api_calls"] == 2 and calls_inside == [True, True]       # both model calls inside the runtime
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in result["messages"])
    assert len(observed_hermes.entries) == 1
    # The host hands HermesRuntime the prepared turn, not a host-built loop closure to call back into.
    assert _no_host_callables(observed_hermes.entries[0]) == []
    agent.close()


def test_chat_facade_returns_the_runtime_final_text(sdk, observed_hermes):
    agent = _agent("chat_completions")
    (_, client), = sdk
    client.chat.completions.create.side_effect = lambda **kw: _response("plain answer")
    assert agent.chat("hello") == "plain answer"
    assert len(observed_hermes.entries) == 1
    agent.close()


def test_iteration_budget_is_enforced_by_the_runtime_loop(sdk, observed_hermes):
    agent = _agent("chat_completions", toolsets=["todo"])
    agent.max_iterations = 1
    (_, client), = sdk
    client.chat.completions.create.side_effect = lambda **kw: _response(tool_calls=_todo_call())
    result = agent.run_conversation("never stops calling tools")
    assert result["api_calls"] <= 2          # one iteration plus at most the documented grace call
    assert result["completed"] is False or result.get("final_response")
    assert len(observed_hermes.entries) == 1 and _no_host_callables(observed_hermes.entries[0]) == []
    agent.close()


class _SyntheticRuntime(nr.AgentRuntime):
    name = api_mode = "synthetic_rt"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "synthetic"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None,
                           final_response="synthetic", agent_persisted=True)


def test_plugin_shaped_runtime_selection_builds_no_hermes_client(sdk, monkeypatch):
    monkeypatch.setitem(nr._REGISTRY, "synthetic_rt", _SyntheticRuntime())
    agent = _agent("synthetic_rt")
    assert agent.run_conversation("hi")["final_response"] == "synthetic"
    assert sdk == [] and agent.client is None
    agent.close()
