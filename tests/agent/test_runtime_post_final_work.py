"""Post-final work ownership: what a runtime that keeps working after the foreground final owes the host.

The contract (agent/agent_runtime.py): ``post_final_work`` declares who owns work that continues after the foreground
turn settled ("none" | "host" | "runtime"); ``pending_work`` exposes what the RUNTIME still owns; ``release_after_turn`` is
the between-turns release the gateway calls and never retires a session under pending work; ``close_session`` is owner
RETIREMENT and ends that work (nothing survives it). A launch scope keeps answering as the turn that launched the work
(``work_owner``), never as a later foreground turn. Real pieces: the host's AIAgent.run_conversation dispatch for the
extension, CodexAppServerSession's drain/ledger and ClaudeCodeSession's owner/workers for the built-ins; only the vendor
process/SDK clients are the scripted fakes the existing native tests use."""
import threading
import time
import types

import pytest

from agent import agent_runtime as nr
from agent.agent_runtime import Release
from agent.runtime_turn_result import turn_result
from agent.transports.native_host_scope import ask_as_scope, capture_host_scope, work_owner


def wait(predicate, what, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


class Lease:
    def __init__(self, route="lease-route"):
        self.route, self._valid = route, True

    def valid(self):
        return self._valid

    def revoke(self):
        self._valid = False


# ---- the base contract ----------------------------------------------------------------------------------------


class Bare(nr.AgentRuntime):
    name = api_mode = "bare_rt"
    session_attr = "_bare_session"

    def __init__(self):
        self.closed = 0

    def eligible(self, provider, requested_provider=""):
        return True

    def close_session(self, agent):
        self.closed += 1
        agent._bare_session = None


def test_an_extension_that_says_nothing_declares_no_post_final_work_and_is_released_between_turns():
    rt, agent = Bare(), types.SimpleNamespace(_bare_session=object())
    assert rt.post_final_work == "none" and rt.pending_work(agent) == ()
    assert rt.release_after_turn(agent) is Release.RELEASED and rt.closed == 1 and agent._bare_session is None
    assert rt.release_after_turn(agent) is Release.NONE and rt.closed == 1


def test_release_never_retires_a_session_under_pending_work_whatever_was_declared():
    class Lies(Bare):
        name = api_mode = "lies_rt"
        pending = ("job-1",)

        def pending_work(self, agent):
            return self.pending
    rt, agent = Lies(), types.SimpleNamespace(_bare_session=object())
    assert rt.release_after_turn(agent) is Release.PENDING and rt.closed == 0 and agent._bare_session is not None
    rt.pending = ()
    assert rt.release_after_turn(agent) is Release.RELEASED and rt.closed == 1


def test_registration_rejects_an_unknown_declaration_and_a_runtime_claim_it_cannot_expose():
    class Unknown(Bare):
        name = api_mode = "unk_rt"
        post_final_work = "sometimes"

    class Silent(Bare):
        name = api_mode = "silent_rt"
        post_final_work = "runtime"  # claims to own post-final work but never reports it

    class Honest(Silent):
        name = api_mode = "honest_rt"

        def pending_work(self, agent):
            return ()
    for bad, text in ((Unknown(), "post_final_work"), (Silent(), "pending_work")):
        with pytest.raises(ValueError, match=text):
            nr.register_runtime(bad)
    try:
        nr.register_runtime(Honest())
    finally:
        nr._REGISTRY.pop("honest_rt", None)


def test_built_in_runtimes_state_who_owns_post_final_work_truthfully():
    assert nr.get_runtime("default").post_final_work == "host"  # delegations/processes live in host registries
    assert nr.get_runtime("default").pending_work(types.SimpleNamespace()) == ()  # the runtime holds nothing


def test_module_release_and_pending_visit_every_live_external_session_and_skip_other_agents(monkeypatch):
    rt = Bare()
    monkeypatch.setitem(nr._REGISTRY, rt.name, rt)
    agent = types.SimpleNamespace(_bare_session=object())
    assert nr.release_after_turn(agent) == {"bare_rt": Release.RELEASED}
    assert nr.release_after_turn(types.SimpleNamespace()) == {}
    assert nr.pending_runtime_work(types.SimpleNamespace()) == ()


# ---- work_owner: the one launch-scope rule ----------------------------------------------------------------------


def _scope(settled, callback):
    scope = capture_host_scope(callback, None)
    scope.settled = settled
    return scope


def test_work_owner_is_the_launching_turn_while_live_then_only_its_own_valid_lease_else_nobody():
    scope, lease = _scope(False, lambda *a, **k: "once"), Lease()
    assert work_owner(scope, None) is scope
    scope.settled = True
    owner = work_owner(scope, lease)
    assert owner is not scope and owner.lease is lease and owner.approval_key == "lease-route"
    assert work_owner(scope, None) is None
    lease.revoke()
    assert work_owner(scope, lease) is None


# ---- extension conformance through the real host dispatch -------------------------------------------------------


class OwnsWork(nr.AgentRuntime):
    """Launches one piece of work the runtime keeps owning after its foreground final."""
    name = api_mode = "owns_rt"
    session_attr = "_owns_session"
    post_final_work = "runtime"

    def __init__(self):
        self.release_work, self.asked, self.events = threading.Event(), [], []
        self.work = None

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        session = self.session(agent)
        return ("job-1",) if session is not None and session["running"] else ()

    def run_turn(self, agent, *, user_message, messages, **turn):
        scope = capture_host_scope(agent._approver, None)
        lease = Lease()
        session = agent._owns_session = {"running": False, "lease": lease, "scope": scope}
        if user_message == "launch":
            session["running"] = True
            self.work = threading.Thread(target=self._work, args=(session,), daemon=True)
            self.work.start()
        messages.append({"role": "assistant", "content": "foreground final"})
        try:
            return turn_result((False, None), messages, api_calls=1, completed=True, error=None,
                               final_response="foreground final", agent_persisted=True)
        finally:
            scope.settled = True  # the foreground turn is over; the work is not

    def _work(self, session):
        self.release_work.wait(10)
        owner = work_owner(session["scope"], session["lease"])
        self.asked.append(ask_as_scope(owner, "touch marker", "post-final ask") if owner is not None else "unavailable")
        session["running"] = False
        self.events.append(("terminal", "job-1"))

    def close_session(self, agent):
        session, agent._owns_session = agent._owns_session, None
        if session is not None and session["running"]:
            session["running"] = False
            session["lease"].revoke()
            self.events.append(("stopped", "job-1"))


@pytest.fixture
def owns(monkeypatch):
    from run_agent import AIAgent
    rt = OwnsWork()
    monkeypatch.setitem(nr._REGISTRY, rt.name, rt)
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode="owns_rt", model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
    agent._spawn_background_review = lambda **kw: None
    calls = {"first": [], "later": []}
    agent._approver = lambda command, description, **kw: calls["first"].append((command, description)) or "once"
    yield rt, agent, calls
    rt.release_work.set()
    agent._owns_session = None
    agent.close()


def test_foreground_final_returns_while_owned_work_runs_and_release_does_not_retire_it(owns):
    rt, agent, _calls = owns
    result = agent.run_conversation("launch")
    assert result["completed"] is True and result["final_response"] == "foreground final"
    assert rt.pending_work(agent) == ("job-1",) and nr.pending_runtime_work(agent) == ("job-1",)
    assert nr.release_after_turn(agent) == {"owns_rt": Release.PENDING}
    assert agent._owns_session is not None and rt.events == []


def test_post_final_ask_is_answered_as_the_launching_turn_never_a_later_foreground_turn(owns):
    rt, agent, calls = owns
    agent.run_conversation("launch")
    later = []
    agent._approver = lambda command, description, **kw: later.append((command, description)) or "deny"
    agent.run_conversation("a later foreground turn")  # replaces the session scope the way a real next turn would
    # the launching turn's scope + lease were captured at launch (session dict of turn 1 is what the work holds)
    rt.release_work.set()
    rt.work.join(5)
    assert rt.asked == ["once"] and calls["first"] == [("touch marker", "post-final ask")]
    assert later == [], "the later turn's approval callback was never borrowed"


def test_ask_after_the_lease_is_gone_is_unavailable_not_borrowed(owns):
    rt, agent, calls = owns
    agent.run_conversation("launch")
    agent._owns_session["lease"].revoke()
    rt.release_work.set()
    rt.work.join(5)
    assert rt.asked == ["unavailable"] and calls["first"] == []


def test_terminal_work_lets_release_retire_the_session_deterministically(owns):
    rt, agent, _calls = owns
    agent.run_conversation("launch")
    rt.release_work.set()
    wait(lambda: rt.pending_work(agent) == (), "the work to finish")
    assert rt.events == [("terminal", "job-1")]
    assert nr.release_after_turn(agent) == {"owns_rt": Release.RELEASED} and agent._owns_session is None


def test_explicit_close_is_retirement_it_ends_pending_work_and_says_so(owns):
    rt, agent, _calls = owns
    agent.run_conversation("launch")
    agent.close()
    assert rt.events == [("stopped", "job-1")] and rt.pending_work(agent) == ()


# ---- Codex: the child ledger + drain behind the same contract ---------------------------------------------------
