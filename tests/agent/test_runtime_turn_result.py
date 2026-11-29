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


def test_missing_completed_is_an_explicit_failure_never_inferred_success_and_keeps_the_text():
    host = msgs()
    out = normalize_turn_result("fourth_rt", {"final_response": "all good", "messages": host}, host)
    assert out["completed"] is False and out["partial"] is True
    assert out["final_response"] == "all good", "the text survives as partial output"
    assert "completed" in out[RESULT_VIOLATIONS_KEY]
    assert "fourth_rt" in out["error"] and "completed" in out["error"]
    assert out["messages"] is host and out["interrupted"] is False


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_non_boolean_completed_is_a_violation_not_truthy_success(bad):
    host = msgs()
    out = normalize_turn_result("rt", {"final_response": "x", "completed": bad, "messages": host}, host)
    assert out["completed"] is False and "completed" in out[RESULT_VIOLATIONS_KEY]


def test_legacy_partial_flag_is_an_explicit_alias_and_is_recorded():
    host = msgs()
    done = normalize_turn_result("rt", {"final_response": "x", "partial": False, "messages": host}, host)
    cut = normalize_turn_result("rt", {"final_response": "x", "partial": True, "messages": host}, host)
    assert done["completed"] is True and cut["completed"] is False
    assert RESULT_VIOLATIONS_KEY not in done and done["result_normalized"] == ["completed<-partial"]
    assert cut["error"] is None or "completed" not in str(cut["error"])


def test_missing_messages_fall_back_to_the_host_list_and_extras_survive():
    host = msgs()
    out = normalize_turn_result("rt", {"final_response": "x", "completed": True, "codex_thread_busy": True}, host)
    assert out["messages"] is host and out["completed"] is True and out["codex_thread_busy"] is True
    assert out["api_calls"] == 0 and out["interrupted"] is False and out["partial"] is False


def test_non_dict_result_is_a_flagged_failure_not_a_crash_or_success():
    host = msgs()
    out = normalize_turn_result("rt", "all good", host)
    assert out["completed"] is False and out["messages"] is host and "result" in out[RESULT_VIOLATIONS_KEY]
    assert "rt" in out["error"]


def test_non_string_final_response_is_flagged_and_text_coerced_without_claiming_success():
    host = msgs()
    out = normalize_turn_result("rt", {"final_response": 42, "completed": True, "messages": host}, host)
    assert out["final_response"] == "42" and out["completed"] is True
    assert out["result_normalized"] == ["final_response<-str"]


def test_non_bool_agent_persisted_is_not_trusted_as_runtime_ownership():
    host = msgs()
    out = normalize_turn_result("rt", {"final_response": "x", "completed": True, "agent_persisted": "yes",
                                       "messages": host}, host)
    assert out["agent_persisted"] is False and out["result_normalized"] == ["agent_persisted<-bool"]


class OmitsCompleted(nr.AgentRuntime):
    name = api_mode = "omits_rt"
    session_attr = "_omits_session"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "looks fine"})
        return {"final_response": "looks fine", "messages": messages}  # a legacy plugin dict: no `completed`


def _agent(tmp_path, monkeypatch, runtime):
    from hermes_state import SessionDB
    from run_agent import AIAgent
    monkeypatch.setitem(nr._REGISTRY, runtime.name, runtime)
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=runtime.api_mode,
                    model="m1", quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                    session_db=SessionDB(db_path=tmp_path / "state.db"), session_id="s-contract")
    agent._spawn_background_review = lambda **kw: None
    return agent


def test_real_host_dispatch_flags_a_plugin_that_omits_completed_with_an_explicit_contract_error(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, OmitsCompleted())
    result = agent.run_conversation("hello")
    assert result["completed"] is False, "never silently inferred successful"
    assert result["final_response"] == "looks fine"
    assert "omits_rt" in result["error"] and "completed" in result["error"]
    assert "completed" in result[RESULT_VIOLATIONS_KEY]
    agent.close()


class Proper(nr.AgentRuntime):
    name = api_mode = "proper_rt"
    session_attr = "_proper_session"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "ok"})
        return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="ok")


def test_real_host_dispatch_leaves_a_proper_public_result_alone_and_writes_no_failure_boundary(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, Proper())
    result = agent.run_conversation("hello")
    assert result["completed"] is True and RESULT_VIOLATIONS_KEY not in result
    assert not [m for m in result["messages"] if m.get("display_kind") == "failed_turn"]
    agent.close()


def test_non_conforming_result_with_text_is_persisted_once_by_the_host_and_flagged_not_a_bare_failed_turn(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, OmitsCompleted())
    result = agent.run_conversation("hello")
    from agent.conversation_loop import _close_durable_failed_turn
    _close_durable_failed_turn(agent, result)  # redelivery: still a no-op
    rows = [(r["role"], r["content"]) for r in agent._session_db.get_messages(agent.session_id)]
    assert rows == [("user", "hello"), ("assistant", "looks fine")], "text kept once, no generic failure row over it"
    assert result["completed"] is False and "omits_rt" in result["error"] and result["agent_persisted"] is True
    agent.close()


class SilentNonConforming(nr.AgentRuntime):
    name = api_mode = "silent_rt"
    session_attr = "_silent_session"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, **turn):
        return {"completed": "yes"}  # no text at all, invalid proof


def test_non_conforming_result_without_text_gets_one_failure_boundary_naming_the_contract_error(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, SilentNonConforming())
    result = agent.run_conversation("hello")
    boundaries = [m for m in result["messages"] if m.get("display_kind") == "failed_turn"]
    assert len(boundaries) == 1 and "silent_rt" in boundaries[0]["display_metadata"]["error"]
    from agent.conversation_loop import _close_durable_failed_turn
    _close_durable_failed_turn(agent, result)
    assert len([m for m in result["messages"] if m.get("display_kind") == "failed_turn"]) == 1
    assert result["final_response"] is None
    agent.close()


class PersistsItself(nr.AgentRuntime):
    name = api_mode = "persists_rt"
    session_attr = "_persists_session"

    def eligible(self, provider, requested_provider=""):
        return True

    def run_turn(self, agent, *, user_message, messages, **turn):
        messages.append({"role": "assistant", "content": "partial so far"})
        agent._flush_messages_to_session_db(messages)
        return turn_result((True, "stop"), messages, api_calls=1, completed=False, error=None,
                           final_response="partial so far", agent_persisted=True)


def test_interrupted_runtime_keeps_partial_text_and_its_own_persistence_ownership(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch, PersistsItself())
    result = agent.run_conversation("hello")
    assert result["completed"] is False and result["interrupted"] is True and result["agent_persisted"] is True
    assert result["final_response"] == "partial so far" and RESULT_VIOLATIONS_KEY not in result
    assert not [m for m in result["messages"] if m.get("display_kind") == "failed_turn"], "durable tail was assistant"
    agent.close()


@pytest.mark.parametrize("given", ["yes", 1, None, "false"])
def test_failure_path_normalizes_agent_persisted_the_same_way_and_keeps_extras(given):
    host = msgs()
    out = normalize_turn_result("probe", {"final_response": "partial", "agent_persisted": given, "codex_thread_busy": True,
                                          "codex_thread_id": "t1"}, host)
    assert out["completed"] is False and out["agent_persisted"] is False
    assert "agent_persisted<-bool" in out[RESULT_NORMALIZED_KEY]
    assert out["codex_thread_busy"] is True and out["codex_thread_id"] == "t1" and out["final_response"] == "partial"


def test_failure_path_keeps_a_valid_true_ownership_and_non_dict_results_claim_none():
    host = msgs()
    out = normalize_turn_result("probe", {"final_response": "p", "agent_persisted": True}, host)
    assert out["completed"] is False and out["agent_persisted"] is True and RESULT_NORMALIZED_KEY not in out
    assert "agent_persisted" not in normalize_turn_result("probe", "text", host)


def test_missing_final_response_is_none_on_both_paths():
    host = msgs()
    assert normalize_turn_result("rt", {"completed": True}, host)["final_response"] is None
    assert normalize_turn_result("rt", {"error": "x"}, host)["final_response"] is None
    assert normalize_turn_result("rt", None, host)["final_response"] is None


class Flusher:
    """Stands in for the agent's own idempotent per-message flush."""
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []

    def _flush_messages_to_session_db(self, messages):
        self.calls.append(list(messages))
        return self.outcome


@pytest.mark.parametrize("given", [None, False, "yes"])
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


@pytest.mark.parametrize("outcome", [None, False])
def test_unwritten_rows_are_reported_not_persisted_so_a_downstream_writer_may_write_them(outcome):
    host = msgs()
    out = finish_runtime_turn(Flusher(outcome), "rt", {"final_response": "x", "completed": True, "messages": host}, host)
    assert out["agent_persisted"] is False


def test_a_flush_that_raises_is_reported_not_persisted_and_never_breaks_the_turn():
    class Boom:
        def _flush_messages_to_session_db(self, messages):
            raise RuntimeError("db down")
    host = msgs()
    out = finish_runtime_turn(Boom(), "rt", {"final_response": "x", "completed": True, "messages": host}, host)
    assert out["agent_persisted"] is False and out["completed"] is True


@pytest.mark.parametrize("flag", [None, False, "yes"])
def test_real_dispatch_writes_each_row_exactly_once_whatever_the_unowned_value(tmp_path, monkeypatch, flag):
    class Unowned(Proper):
        name = api_mode = "unowned_rt"

        def run_turn(self, agent, *, user_message, messages, **turn):
            messages.append({"role": "assistant", "content": "ok"})
            extra = {} if flag is None else {"agent_persisted": flag}
            return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="ok", **extra)
    agent = _agent(tmp_path, monkeypatch, Unowned())
    result = agent.run_conversation("hello")
    agent._flush_messages_to_session_db(result["messages"])  # a later exit path re-flushes: still once
    rows = [(r["role"], r["content"]) for r in agent._session_db.get_messages(agent.session_id)]
    assert rows == [("user", "hello"), ("assistant", "ok")] and result["agent_persisted"] is True
    agent.close()


def test_real_dispatch_does_not_duplicate_rows_a_runtime_flushed_itself_with_the_agent_flush(tmp_path, monkeypatch):
    class SelfFlush(Proper):
        name = api_mode = "selfflush_rt"

        def run_turn(self, agent, *, user_message, messages, **turn):
            messages.append({"role": "assistant", "content": "ok"})
            agent._flush_messages_to_session_db(messages)
            return turn_result((False, None), messages, api_calls=1, completed=True, error=None, final_response="ok")  # omits the flag
    agent = _agent(tmp_path, monkeypatch, SelfFlush())
    result = agent.run_conversation("hello")
    rows = [(r["role"], r["content"]) for r in agent._session_db.get_messages(agent.session_id)]
    assert rows == [("user", "hello"), ("assistant", "ok")] and result["agent_persisted"] is True
    agent.close()


def _turn_result_calls(source):
    """Every ``_turn_result(...)`` call expression in a module, paren-balanced."""
    calls, at = [], source.find("_turn_result(")
    while at != -1:
        depth, end = 0, at
        for end in range(at + len("_turn_result"), len(source)):
            depth += (source[end] == "(") - (source[end] == ")")
            if depth == 0:
                break
        calls.append(source[at:end + 1])
        at = source.find("_turn_result(", end)
    return [c for c in calls if not c.startswith("_turn_result(interrupt")]
