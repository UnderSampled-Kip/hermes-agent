"""The common progress contract: a runtime publishes pre-final activity through the ``progress`` publisher the host hands
it; it lands on the display callbacks every host surface already attaches for ordinary Hermes (no separate channel),
while the final response and canonical messages stay exact and separately settled. The publisher belongs to its turn.

Real pieces: AIAgent.run_conversation dispatch, the agent's own display callbacks, the Codex event bridge, and
ClaudeCodeSession's reader (scripted SDK client); no provider or native process."""
import types

import pytest

from agent import agent_runtime as nr
from agent.runtime_progress import RuntimeProgress
from agent.runtime_turn_result import turn_result


def _agent(**callbacks):
    seen = types.SimpleNamespace(deltas=[], interim=[], progress=[], starts=[], completes=[], touched=[])
    agent = types.SimpleNamespace(
        _fire_stream_delta=seen.deltas.append,
        _emit_interim_assistant_message=seen.interim.append,
        tool_progress_callback=lambda *a, **k: seen.progress.append((a, k)),
        tool_start_callback=lambda *a: seen.starts.append(a),
        tool_complete_callback=lambda *a: seen.completes.append(a),
        _touch_activity=seen.touched.append, show_commentary=True, **callbacks)
    return agent, seen


def test_publisher_maps_foreground_progress_onto_the_existing_callbacks():
    agent, seen = _agent()
    progress = RuntimeProgress(agent, "ext_rt")
    progress.text("hel")
    progress.interim("checking", streamed="chec")
    progress.tool_started("c1", "terminal", {"command": "ls"}, preview="ls")
    progress.tool_completed("c1", "terminal", {"command": "ls"}, result="a b", is_error=False, duration=0.5)
    progress.alive("ext working")
    assert seen.deltas == ["hel"] and seen.interim == [{"role": "assistant", "content": "checking"}]
    assert agent._current_streamed_assistant_text == "chec"
    assert seen.progress[0] == (("tool.started", "terminal", "ls", {"command": "ls"}), {})
    assert seen.progress[1] == (("tool.completed", "terminal", None, None), {"duration": 0.5, "is_error": False, "result": "a b"})
    assert seen.starts == [("c1", "terminal", {"command": "ls"})] and seen.completes == [("c1", "terminal", {"command": "ls"}, "a b")]
    assert seen.touched == ["ext working"]


def test_commentary_hidden_keeps_narration_off_and_a_buggy_consumer_never_breaks_the_turn():
    agent, seen = _agent()
    agent.show_commentary = False
    agent.tool_progress_callback = lambda *a, **k: 1 / 0
    progress = RuntimeProgress(agent, "ext_rt")
    progress.interim("narration")
    progress.tool_started("c1", "t")  # a raising consumer is guarded
    progress.text("still flows")
    assert seen.interim == [] and seen.deltas == ["still flows"]


def test_reasoning_reaches_only_its_own_sink_and_missing_callbacks_are_fine():
    progress = RuntimeProgress(types.SimpleNamespace(), "ext_rt")
    progress.text("x")
    progress.reasoning("r")
    progress.tool_started("c", "t")
    seen = []
    agent = types.SimpleNamespace(_fire_stream_delta=lambda t: seen.append(("text", t)),
                                  _fire_reasoning_delta=lambda t: seen.append(("reasoning", t)))
    progress = RuntimeProgress(agent, "ext_rt")
    progress.reasoning("thinking")
    progress.text("visible")
    progress.close()
    progress.reasoning("late")
    assert seen == [("reasoning", "thinking"), ("text", "visible")]


def test_take_streamed_hands_back_the_message_boundary_text_once():
    agent = types.SimpleNamespace(_current_streamed_assistant_text="streamed so far")
    progress = RuntimeProgress(agent, "ext_rt")
    assert progress.take_streamed() == "streamed so far" and agent._current_streamed_assistant_text == ""
    assert progress.take_streamed() == ""
    agent._current_streamed_assistant_text = "after close"
    progress.close()
    assert progress.take_streamed() == "" and agent._current_streamed_assistant_text == "after close"


# ---- registration / declaration ---------------------------------------------------------------------------------


class Quiet(nr.AgentRuntime):
    name = api_mode = "quiet_rt"

    def eligible(self, provider, requested_provider=""):
        return True


def test_progress_declaration_defaults_to_none_and_registration_rejects_unknown_values():
    assert Quiet().progress == "none"

    class Bad(Quiet):
        name = api_mode = "bad_progress_rt"
        progress = "sometimes"
    with pytest.raises(ValueError, match="progress"):
        nr.register_runtime(Bad())


def test_built_ins_declare_how_they_publish_progress_truthfully():
    assert nr.get_runtime("default").progress == "host"            # the loop calls the callbacks itself


# ---- extension conformance through the real host dispatch -------------------------------------------------------


class Streams(nr.AgentRuntime):
    name = api_mode = "streams_rt"
    session_attr = "_streams_session"
    progress = "turn"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, progress, **turn):
        self.log = []
        progress.text("par")
        progress.interim("looking")
        progress.tool_started("c1", "terminal", {"command": "ls"}, preview="ls")
        progress.tool_completed("c1", "terminal", {"command": "ls"}, result="OUT")
        self.log.append(("consumers_saw_before_final", list(getattr(agent, "_probe", []))))
        messages.append({"role": "assistant", "content": "the final"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None,
                           final_response="the final", agent_persisted=True)


def _real_agent(api_mode):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=api_mode, model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    return agent


@pytest.fixture
def register(monkeypatch):
    def add(runtime):
        monkeypatch.setitem(nr._REGISTRY, runtime.name, runtime)
        return runtime
    return add


def test_real_host_dispatch_hands_the_publisher_and_pre_final_activity_reaches_attached_consumers(register):
    rt = register(Streams())
    agent = _real_agent("streams_rt")
    agent._probe, progress_events, deltas = [], [], []
    agent.stream_delta_callback = lambda t: (deltas.append(t), agent._probe.append("delta"))
    agent.tool_progress_callback = lambda *a, **k: (progress_events.append((a, k)), agent._probe.append("tool"))
    result = agent.run_conversation("go")
    [(label, seen_by_consumers)] = rt.log
    assert label == "consumers_saw_before_final" and seen_by_consumers.count("delta") == 1 and "tool" in seen_by_consumers, \
        "the consumers already had the activity while the runtime was still inside its turn"
    assert deltas == ["par"] and [a[0] for a, _ in progress_events] == ["tool.started", "tool.completed"]
    # separately settled: the final and canonical messages are exactly what the runtime returned
    assert result["final_response"] == "the final" and result["completed"] is True
    assert [m["content"] for m in result["messages"] if m["role"] == "assistant"] == ["the final"]
    assert "par" not in repr(result["messages"]) and "looking" not in repr(result["messages"])
    agent.close()


def test_a_runtime_that_declares_no_progress_still_gets_a_publisher(register):
    seen = {}

    class Silent(Streams):
        name = api_mode = "silent_progress_rt"
        progress = "none"

        def run_turn(self, agent, **turn):
            seen["progress"] = turn.get("progress")
            return turn_result((False, None), turn["messages"], api_calls=0, completed=True, error=None,
                               final_response="ok", agent_persisted=True)
    agent = _real_agent(register(Silent()).api_mode)
    agent.run_conversation("go")
    assert isinstance(seen["progress"], RuntimeProgress) and seen["progress"].runtime == "silent_progress_rt"
    agent.close()


def test_ordinary_hermes_is_handed_no_publisher_it_keeps_its_native_callbacks(monkeypatch):
    got = {}
    default = nr.get_runtime("default")
    monkeypatch.setattr(default, "run_turn", lambda agent, **turn: got.update(turn) or {
        "final_response": "x", "messages": [], "completed": True})
    agent = _real_agent("chat_completions")
    agent.run_conversation("go")
    assert set(got) == {"context", "system_message", "moa_config", "prelude"}, \
        "no duplicate progress channel for the ordinary loop"
    agent.close()


# ---- applicable built-in runtime paths: the same existing callbacks ---------------------------------------------


# ---- lifetime: a publisher belongs to its launching turn ----------------------------------------------------------


def test_a_publisher_is_bound_to_its_launching_callbacks_not_to_whatever_the_agent_holds_later():
    log = []
    agent = types.SimpleNamespace(show_commentary=True, _fire_stream_delta=lambda t: log.append(("A", t)))
    progress = RuntimeProgress(agent, "extension")
    agent._fire_stream_delta = lambda t: log.append(("B", t))  # the next turn rewires the agent
    progress.text("during turn A")
    progress.close()
    progress.text("late turn A")
    assert log == [("A", "during turn A")]


def test_after_settlement_every_call_is_a_no_op_and_close_is_idempotent():
    agent, seen = _agent()
    progress = RuntimeProgress(agent, "extension")
    progress.close()
    progress.close()
    for call in (lambda: progress.text("x"), lambda: progress.interim("y"), lambda: progress.tool_started("c", "t"),
                 lambda: progress.tool_completed("c", "t"), lambda: progress.alive("z")):
        call()
    assert progress.closed is True
    assert (seen.deltas, seen.interim, seen.progress, seen.starts, seen.completes, seen.touched) == ([], [], [], [], [], [])


class Retains(nr.AgentRuntime):
    name = api_mode = "retains_rt"
    session_attr = "_retains_session"
    progress = "turn"
    fail = False

    def __init__(self):
        self.handles = []

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, progress, **turn):
        self.handles.append(progress)
        progress.text(f"live:{user_message}")
        if self.fail:
            raise RuntimeError("runtime blew up")
        messages.append({"role": "assistant", "content": "final"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="final",
                           agent_persisted=True)


def test_real_dispatch_ends_the_publisher_at_settlement_so_a_retained_handle_never_borrows_the_next_turn(register):
    rt = register(Retains())
    agent = _real_agent("retains_rt")
    log = []
    agent.stream_delta_callback = lambda t: log.append(("A", t))
    assert agent.run_conversation("one")["final_response"] == "final"
    first = rt.handles[0]
    assert first.closed is True and ("A", "live:one") in log
    log.clear()
    agent.stream_delta_callback = lambda t: log.append(("B", t))  # turn two is wired to another consumer
    first.text("late turn A")
    assert log == []
    agent.run_conversation("two")
    assert ("B", "live:two") in log and rt.handles[1] is not first and rt.handles[1].closed is True
    agent.close()


def test_a_runtime_that_raises_still_ends_its_publisher(register):
    rt = register(Retains())
    rt.fail = True
    agent = _real_agent("retains_rt")
    with pytest.raises(RuntimeError, match="blew up"):
        agent.run_conversation("boom")
    assert rt.handles[0].closed is True
    agent.close()
