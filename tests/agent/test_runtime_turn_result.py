"""The public canonical turn-result contract an AgentRuntime returns, and how the host normalizes it at dispatch.

A registered extension builds its result through ``agent.runtime_turn_result`` (no private Codex helper). The host
validates it ONCE at the runtime-dispatch boundary: a well-formed result passes through untouched; a plugin dict that
omits ``completed`` is NEVER inferred successful from its text - it becomes an explicit, flagged failure that keeps
the text as partial output, instead of being quietly classified incomplete by the failure-boundary persistence."""
import pytest

from agent import agent_runtime as nr
from agent.runtime_turn_result import RESULT_NORMALIZED_KEY, RESULT_VIOLATIONS_KEY, finish_runtime_turn, normalize_turn_result, turn_result


def msgs():
    return [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "done"}]


def test_public_builder_is_the_one_native_builder_and_shapes_success_failure_and_interrupt():
    # (the Codex and Claude plugin suites pin that their runtimes use this same builder)
    ok = turn_result((False, None), msgs(), api_calls=1, completed=True, error=None, final_response="done")
    assert ok["completed"] is True and ok["partial"] is False and ok["interrupted"] is False and ok["error"] is None
    cut = turn_result((True, "stop"), msgs(), api_calls=1, completed=False, error=None, final_response="half",
                      agent_persisted=True)
    assert cut["completed"] is False and cut["partial"] is True and cut["interrupted"] is True
    assert cut["interrupt_message"] == "stop" and cut["final_response"] == "half" and cut["agent_persisted"] is True


def test_well_formed_result_passes_through_the_same_object_untouched():
    host = msgs()
    result = turn_result((False, None), host, api_calls=1, completed=True, error=None, final_response="done",
                         codex_thread_busy=True, codex_thread_id="t1")
    snapshot = dict(result)
    assert normalize_turn_result("rt", result, host) is result and result == snapshot
    assert RESULT_VIOLATIONS_KEY not in result


@pytest.mark.parametrize("extra", [{}, {"completed": "yes", "partial": False}], ids=["missing", "non_bool"])
def test_missing_or_non_boolean_completed_is_an_explicit_failure_never_inferred_success_and_keeps_the_text(extra):
    host = msgs()
    out = normalize_turn_result("fourth_rt", {"final_response": "all good", "messages": host, **extra}, host)
    assert out["completed"] is False and out["partial"] is True
    assert out["final_response"] == "all good", "the text survives as partial output"
    assert "completed" in out[RESULT_VIOLATIONS_KEY]
    assert "fourth_rt" in out["error"] and "completed" in out["error"]
    assert out["messages"] is host and out["interrupted"] is False


def test_legacy_partial_flag_is_an_explicit_alias_and_is_recorded():
    host = msgs()
    done = normalize_turn_result("rt", {"final_response": "x", "partial": False, "messages": host}, host)
    cut = normalize_turn_result("rt", {"final_response": "x", "partial": True, "messages": host}, host)
    assert done["completed"] is True and cut["completed"] is False
    assert RESULT_VIOLATIONS_KEY not in done and done["result_normalized"] == ["completed<-partial"]
    assert cut["error"] is None or "completed" not in str(cut["error"])


def test_non_dict_result_is_a_flagged_failure_not_a_crash_or_success():
    host = msgs()
    out = normalize_turn_result("rt", "all good", host)
    assert out["completed"] is False and out["messages"] is host and "result" in out[RESULT_VIOLATIONS_KEY]
    assert "rt" in out["error"] and out["final_response"] is None and "agent_persisted" not in out


def test_bad_shapes_are_repaired_and_recorded_without_claiming_success_or_ownership():
    host = msgs()
    out = normalize_turn_result("rt", {"final_response": 42, "completed": True, "agent_persisted": "yes", "messages": host}, host)
    assert out["completed"] is True and out["final_response"] == "42" and out["agent_persisted"] is False
    assert out[RESULT_NORMALIZED_KEY] == ["final_response<-str", "agent_persisted<-bool"]


def test_failure_path_repairs_the_same_shapes_and_keeps_extras():
    out = normalize_turn_result("probe", {"final_response": 42, "agent_persisted": "yes", "codex_thread_busy": True,
                                          "codex_thread_id": "t1"}, msgs())
    assert out["completed"] is False and out["final_response"] == "42" and out["agent_persisted"] is False
    assert out[RESULT_NORMALIZED_KEY] == ["final_response<-str", "agent_persisted<-bool"]
    assert out["codex_thread_busy"] is True and out["codex_thread_id"] == "t1"


class Flusher:
    """Stands in for the agent's own idempotent per-message flush."""
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def _flush_messages_to_session_db(self, messages):
        self.calls.append(list(messages))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("given", [None, "yes"], ids=["absent", "non_bool"])
def test_host_persists_unowned_results_at_dispatch_and_marks_them_persisted(given):
    host, agent = msgs(), Flusher(True)
    raw = {"final_response": "x", "completed": True, "messages": host, **({} if given is None else {"agent_persisted": given})}
    out = finish_runtime_turn(agent, "rt", raw, host)
    assert len(agent.calls) == 1 and out["agent_persisted"] is True


def test_runtime_owned_persistence_is_never_flushed_again_by_the_host():
    host, agent = msgs(), Flusher(True)
    out = finish_runtime_turn(agent, "rt", turn_result((False, None), host, api_calls=1, completed=True, error=None,
                                                       final_response="x", agent_persisted=True), host)
    assert agent.calls == [] and out["agent_persisted"] is True


@pytest.mark.parametrize("outcome", [None, RuntimeError("db down")], ids=["nothing_written", "flush_raised"])
def test_unwritten_rows_are_reported_not_persisted_so_a_downstream_writer_may_write_them(outcome):
    host = msgs()
    out = finish_runtime_turn(Flusher(outcome), "rt", {"final_response": "x", "completed": True, "messages": host}, host)
    assert out["agent_persisted"] is False and out["completed"] is True


class Stub(nr.AgentRuntime):
    name = api_mode = "stub_rt"
    session_attr = "_stub_session"

    def eligible(self, provider, requested_provider=""):
        return True


class OmitsCompleted(Stub):
    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "looks fine"})
        return {"final_response": "looks fine", "messages": messages}  # a legacy plugin dict: no `completed`


class NoTextInvalidProof(Stub):
    def run_turn(self, agent, *, user_message, messages, **turn):
        return {"completed": "yes"}


class InterruptedPersistsItself(Stub):
    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "partial so far"})
        agent._flush_messages_to_session_db(messages)
        return turn_result((True, "stop"), messages, api_calls=1, completed=False, error=None,
                           final_response="partial so far", agent_persisted=True)


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    """One real ``run_conversation`` turn of a real AIAgent + SessionDB through ``runtime``: (agent, result)."""
    from hermes_state import SessionDB
    from run_agent import AIAgent
    agents = []

    def run(runtime):
        monkeypatch.setitem(nr._REGISTRY, runtime.name, runtime)
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=runtime.api_mode,
                        model="m1", quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                        session_db=SessionDB(db_path=tmp_path / "state.db"), session_id="s-contract")
        agent._spawn_background_review = lambda **kw: None
        agents.append(agent)
        return agent, agent.run_conversation("hello")

    yield run
    for agent in agents:
        agent.close()


def _rows(agent):
    return [(r["role"], r["content"]) for r in agent._session_db.get_messages(agent.session_id)]


def _boundaries(result):
    return [m for m in result["messages"] if m.get("display_kind") == "failed_turn"]


def test_real_dispatch_flags_a_plugin_that_omits_completed_and_persists_its_text_once(dispatch):
    from agent.conversation_loop import _close_durable_failed_turn
    agent, result = dispatch(OmitsCompleted())
    assert result["completed"] is False, "never silently inferred successful"
    assert result["final_response"] == "looks fine" and result["agent_persisted"] is True
    assert "stub_rt" in result["error"] and "completed" in result["error"]
    assert "completed" in result[RESULT_VIOLATIONS_KEY]
    _close_durable_failed_turn(agent, result)  # redelivery: still a no-op
    assert _rows(agent) == [("user", "hello"), ("assistant", "looks fine")], "text kept once, no generic failure row over it"


def test_non_conforming_result_without_text_gets_one_failure_boundary_naming_the_contract_error(dispatch):
    from agent.conversation_loop import _close_durable_failed_turn
    agent, result = dispatch(NoTextInvalidProof())
    boundaries = _boundaries(result)
    assert len(boundaries) == 1 and "stub_rt" in boundaries[0]["display_metadata"]["error"]
    _close_durable_failed_turn(agent, result)
    assert len(_boundaries(result)) == 1 and result["final_response"] is None


def test_interrupted_runtime_keeps_partial_text_and_its_own_persistence_ownership(dispatch):
    _agent, result = dispatch(InterruptedPersistsItself())
    assert result["completed"] is False and result["interrupted"] is True and result["agent_persisted"] is True
    assert result["final_response"] == "partial so far" and RESULT_VIOLATIONS_KEY not in result
    assert not _boundaries(result), "durable tail was assistant"
