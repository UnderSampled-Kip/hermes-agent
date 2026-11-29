"""A busy-preempt for a new message must not cancel that message's own turn.

Replay of a Matrix incident: a user message arrived while a native-runtime turn (Codex) was still starting.
The gateway's interrupt-mode busy preempt interrupted the running agent so the message would run next, but the
native session did not exist yet, so the runtime never saw the interrupt, finished its turn normally, and left
the soft "user sent a new message" flag on the cached agent. The message's own generation then adopted that
agent and its lease admission aborted at the first check: "Stopped before this turn started. Your message was
not processed." Real pieces: the session authority's FIFO drain and adoption, the gateway busy interrupt, the
AIAgent.run_conversation dispatch and lease admission against a real SessionDB; only the native session is a stub.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr
from agent.native_runtime_host import NativeRuntime
from agent.runtime_turn_result import turn_result
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit, _wire_turn_agent

USER_TEXT = "What can you do to improve? This happens a lot."


class LateSessionRuntime(NativeRuntime):
    """Codex's settlement shape: the host interrupt is consumed only when the native turn reports one
    (``host.consume_interrupt(turn.interrupted)``); an interrupt landing before the native session exists is
    never seen by the native turn."""
    name = api_mode = "late_session_rt"
    session_attr = "_late_session"

    def __init__(self):
        self.turns, self.before_native_session = [], None

    def eligible(self, provider, requested_provider=""):
        return True

    def run_native_turn(self, host, *, user_message, messages, **turn):
        hook, self.before_native_session = self.before_native_session, None
        if hook is not None:
            hook()
        self.turns.append(user_message)
        messages.append({"role": "assistant", "content": f"answered: {user_message}"})
        return turn_result(host.consume_interrupt(False), messages, api_calls=1, completed=True, error=None,
                           final_response=f"answered: {user_message}", agent_persisted=True)


@pytest.fixture
def runtime(monkeypatch):
    rt = LateSessionRuntime()
    monkeypatch.setitem(nr._runtime_registry._providers, rt.name, rt)
    return rt


def _agent(db, api_mode):
    from run_agent import AIAgent
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=api_mode, model="m1",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                    session_db=db, session_id="s")
    agent._spawn_background_review = lambda **kw: None
    return agent


async def _busy_interrupt(agent, text):
    """The gateway's interrupt-mode busy preempt (``_busy_interrupt_and_ack``'s interrupt step)."""
    from gateway.run_busy import GatewayBusySessionMixin
    runner = SimpleNamespace(_pending_event_audio_paths=lambda event: [])
    event = SimpleNamespace(text=text, media_urls=[], source=None)
    await GatewayBusySessionMixin._interrupt_running_agent_for_busy_event(runner, event, None, agent)


@pytest.mark.asyncio
async def test_busy_preempt_before_the_native_session_exists_does_not_cancel_the_new_message(
        tmp_path, monkeypatch, runtime):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    agent = _agent(db, runtime.api_mode)  # the route's cached agent, reused by every generation
    loop = asyncio.get_running_loop()
    results = {}

    def preempt():
        # Runs on the turn's executor thread while the delegation-completion turn starts its native session.
        asyncio.run_coroutine_threadsafe(_submit(authority, "user", USER_TEXT), loop).result(5)
        asyncio.run_coroutine_threadsafe(_busy_interrupt(agent, USER_TEXT), loop).result(5)
    runtime.before_native_session = preempt

    async def execute(authority, ref, row):
        def run():
            _wire_turn_agent(authority, row["generation"], agent)
            return agent.run_conversation(row["payload"]["text"])
        results[row["request_id"]] = await asyncio.to_thread(run)
        return "done"
    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)

    with db:
        await _submit(authority, "delegation-complete")
        for _ in range(2):  # the drain may finish between the two admissions
            await asyncio.wait_for(authority.sessions["s"].task, 10)
            if "user" in results:
                break
        stored = db.get_messages_as_conversation("s")
    agent.close()

    assert results["delegation-complete"]["final_response"] == "answered: delegation-complete"
    user = results["user"]
    assert user["api_calls"] == 1 and not user.get("interrupted"), user["final_response"]
    assert runtime.turns == ["delegation-complete", USER_TEXT]  # each admission ran exactly once
    assert [m["content"] for m in stored if m["role"] == "user"] == ["delegation-complete", USER_TEXT]


@pytest.mark.asyncio
async def test_a_preempt_aimed_at_the_adopted_generation_still_interrupts_it(tmp_path, monkeypatch, runtime):
    """Control: only a preempt left over from an earlier turn is dropped; one that lands on this generation's
    adopted agent still ends this turn (its input is carried to the follow-up, not lost)."""
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    agent = _agent(db, runtime.api_mode)
    results = {}

    async def execute(authority, ref, row):
        def run():
            _wire_turn_agent(authority, row["generation"], agent)
            agent.interrupt("a later message")
            return agent.run_conversation(row["payload"]["text"])
        results[row["request_id"]] = await asyncio.to_thread(run)
        return "done"
    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)

    with db:
        await _submit(authority, "preempted")
        await asyncio.wait_for(authority.sessions["s"].task, 10)
    agent.close()

    result = results["preempted"]
    assert result["interrupted"] is True and result["api_calls"] == 0 and runtime.turns == []
    assert result["messages"][-1]["content"] == "preempted"  # carried for the follow-up turn


@pytest.mark.asyncio
async def test_a_stop_aimed_at_the_next_generation_still_stops_it(tmp_path, monkeypatch, runtime):
    """Control: the fix must not swallow a Stop the authority latched for the generation that adopts the agent."""
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    agent = _agent(db, runtime.api_mode)
    claimed, stopped = asyncio.Event(), asyncio.Event()
    results = {}

    async def execute(authority, ref, row):
        claimed.set()
        await asyncio.wait_for(stopped.wait(), 5)

        def run():
            _wire_turn_agent(authority, row["generation"], agent)
            return agent.run_conversation(row["payload"]["text"])
        results[row["request_id"]] = await asyncio.to_thread(run)
        return "done"
    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    authority.runner._cached_agent_for = {}.get  # the claim has not adopted an agent yet

    with db:
        await _submit(authority, "stopped")
        await asyncio.wait_for(claimed.wait(), 5)
        await authority.interrupt(ACTOR, REF, authority._handle(REF).execution_generation)
        stopped.set()
        await asyncio.wait_for(authority.sessions["s"].task, 10)
    agent.close()

    assert results["stopped"]["interrupted"] is True and runtime.turns == []
