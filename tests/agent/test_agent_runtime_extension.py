"""One synthetic FOURTH runtime, registered only through the public contract (agent.agent_runtime.register_runtime),
is selected by config, admitted, executed through the REAL host loop (AIAgent.run_conversation), interrupted, asked for its
advertised compaction through the REAL compress_context routing, and retired on switch - with no edit to any vendor list.
No provider, no native process."""
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr


class FourthRuntime(nr.AgentRuntime):
    name = api_mode = "fourth_rt"
    session_attr = "_fourth_session"

    def __init__(self, log):
        self.log = log

    def eligible(self, provider, requested_provider=""):
        return provider == "openai"

    def run_turn(self, agent, *, user_message, messages, **turn):
        self.log.append(("run_turn", user_message, agent.model, agent.provider))
        from agent.runtime_turn_result import turn_result
        messages.append({"role": "assistant", "content": "fourth says hi"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="fourth says hi",
                            agent_persisted=True)

    def close_session(self, agent):
        self.log.append("close")

    def native_auto_compaction(self, agent):
        return True

    def compact(self, agent, *, messages, system_message, **kw):
        self.log.append(("compact", kw.get("force")))
        return messages, system_message or ""


@pytest.fixture
def fourth(monkeypatch):
    log = []
    monkeypatch.setitem(nr._runtime_registry._providers, "fourth_rt", FourthRuntime(log))
    return log


def test_selection_admission_and_eligibility_without_editing_vendor_lists(fourth, monkeypatch):
    from hermes_cli import runtime_provider as rp
    cfg = {"model": {"provider": "openai", "default": "m1"}, "runtime": {"agent": "fourth_rt"}}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    rung = {"provider": "openai", "api_mode": "chat_completions", "api_key": "k", "base_url": "https://x.invalid/v1", "source": "t"}
    monkeypatch.setattr(rp, "_ladder_rungs", lambda *a, **k: [dict(rung)])
    got = rp.resolve_runtime_provider(requested="openai", target_model="m1")
    assert got["api_mode"] == "fourth_rt" and got["base_url"] == rung["base_url"]            # route untouched
    assert rp.resolve_runtime_provider(requested="openai", runtime_selection="default")["api_mode"] == "chat_completions"
    monkeypatch.setattr(rp, "_ladder_rungs", lambda *a, **k: [dict(rung, provider="openrouter")])
    with pytest.raises(rp.RuntimeSelectionError, match="refusing to fall back"):
        rp.resolve_runtime_provider(requested="openrouter")


def test_real_host_loop_dispatches_interrupts_compacts_and_retires(fourth, tmp_path, monkeypatch):
    from run_agent import AIAgent
    import agent.interrupt_control as ic
    from agent.agent_runtime_helpers import _retire_stale_runtime_sessions
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode="fourth_rt", model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    assert agent.api_mode == "fourth_rt"                                           # admitted, not rewritten to a wire mode
    result = agent.run_conversation("hello fourth")
    assert result["final_response"] == "fourth says hi"
    assert fourth[0] == ("run_turn", "hello fourth", "m1", "openai")               # real host dispatch, caller's model/provider
    # interrupt through the registry slot
    seen = []
    agent._fourth_session = SimpleNamespace(request_interrupt=lambda: seen.append("interrupt"))
    ic._ic_runtime_session_method(agent, "request_interrupt")()
    nr.get_runtime("fourth_rt").request_interrupt(agent)
    assert seen == ["interrupt", "interrupt"]
    agent._drain_transports_after_abandonment(reason="test")                      # abandoned-worker drain path
    assert seen.count("interrupt") == 3
    # advertised compaction through the real routing; auto-compaction ownership honoured
    from agent.turn_context_compaction import _runtime_native_auto_compaction
    assert _runtime_native_auto_compaction(agent) is True
    msgs = [{"role": "user", "content": "keep"}]
    out, _ = agent._compress_context(msgs, "sys", force=True)
    assert out is msgs and ("compact", True) in fourth
    # leaving the runtime retires its session
    _retire_stale_runtime_sessions(SimpleNamespace(api_mode="chat_completions"), "fourth_rt")
    assert "close" in fourth
    agent.close()


def test_default_runtime_uses_the_same_host_run_turn_contract(monkeypatch):
    from run_agent import AIAgent
    runtime = nr.get_runtime("default")
    called = []
    original = runtime.run_turn

    def observed(agent, **turn):
        called.append(turn)
        return original(agent, **turn)

    monkeypatch.setattr(runtime, "run_turn", observed)
    monkeypatch.setattr("agent.hermes_runtime._iterate", lambda agent, state, prelude: {
        "final_response": "ordinary Hermes", "messages": state.messages, "completed": True,
    })
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode="chat_completions",
                    model="m1", quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    result = agent.run_conversation("hello default")
    assert result["final_response"] == "ordinary Hermes"
    # The prepared turn itself, the same host turn the native runtimes' input is projected from; no loop callback.
    assert len(called) == 1 and called[0]["context"].user_message == "hello default"
    assert not any(callable(value) for value in called[0].values())
    agent.close()


class SplitIdentityRuntime(FourthRuntime):
    """Public name (what users select) differs from the api_mode the resolver stamps."""
    name, api_mode = "review_name", "review_mode"
    session_attr = "_review_session"


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(nr._runtime_registry, "_providers", dict(nr._runtime_registry._providers))
    log = []
    nr.register_runtime(SplitIdentityRuntime(log))
    return log


def test_runtime_with_distinct_name_and_api_mode_resolves_by_either_and_dispatches(split, monkeypatch):
    from run_agent import AIAgent
    from hermes_cli import runtime_provider as rp
    assert nr.get_runtime("review_name") is nr.get_runtime("review_mode") is not None
    cfg = {"model": {"provider": "openai", "default": "m1"}, "runtime": {"agent": "review_name"}}
    monkeypatch.setattr(rp, "load_config", lambda: cfg)
    rung = {"provider": "openai", "api_mode": "chat_completions", "api_key": "k", "base_url": "https://x.invalid/v1", "source": "t"}
    monkeypatch.setattr(rp, "_ladder_rungs", lambda *a, **k: [dict(rung)])
    got = rp.resolve_runtime_provider(requested="openai", target_model="m1")
    assert got["api_mode"] == "review_mode"
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=got["api_mode"], model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    assert agent.run_conversation("hello split")["final_response"] == "fourth says hi"   # not the silent Hermes fallback
    assert split[0] == ("run_turn", "hello split", "m1", "openai")
    agent.close()


def test_register_runtime_rejects_name_and_api_mode_collisions(split):
    class Clash(SplitIdentityRuntime):
        name, api_mode = "other", "review_mode"          # steals an existing api_mode

    class Clash2(SplitIdentityRuntime):
        name, api_mode = "review_mode", "zzz"            # name equals another runtime's api_mode

    for bad in (Clash, Clash2):
        with pytest.raises(ValueError, match="collides"):
            nr.register_runtime(bad([]))
    assert nr.get_runtime("other") is None and nr.get_runtime("zzz") is None
    nr.register_runtime(SplitIdentityRuntime([]))        # idempotent re-registration of the same runtime is allowed
