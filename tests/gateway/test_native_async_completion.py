"""A finished background task reaches a live native session as automated input, through the existing completion route.

The consumer is ``_inject_watch_notification`` (the async-delegation / process completion path every push adapter
shares). Real pieces: that method, ``offer_native_completion`` and the runtime dispatch; each plugin's suite runs its
own session half. What changes is only WHO takes the event: a running turn short-circuits the session-FIFO text wake;
everything else (an idle session, a pinned-elsewhere event) stays exactly the old path.
"""
import asyncio
import threading
import types
from unittest.mock import AsyncMock

import pytest

from agent.agent_runtime import Fate
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run_busy import GatewayBusySessionMixin
from gateway.run_notifications import GatewayNotificationsMixin
from gateway.session import SessionSource

KEY = "agent:main:local:dm:sess-1"


def evt(**kw):
    return {"type": "async_delegation", "delegation_id": "deleg-1", "session_key": KEY, "status": "completed",
            "parent_session_id": "sess-1", "goal": "build it", "summary": "BUILD-OK 42 tests", **kw}


def source(platform=Platform.LOCAL):
    return SessionSource(platform=platform, chat_id="sess-1", chat_type="dm", user_id="u1")


class Host:
    """The slice of GatewayRunner the completion route reads, with the real mixin methods bound."""

    def __init__(self, agent=None, platform=Platform.LOCAL, push=True):
        self.src = source(platform)
        self.agent = agent
        self.woken, self.events = [], []
        adapter = types.SimpleNamespace(handle_message=self._handle)
        if not push:
            adapter.supports_async_delivery = False
        self.adapter = adapter
        self.adapters = {}
        self._agent_cache = {KEY: (agent, "cfg", 0)} if agent is not None else {}
        self._agent_cache_lock = threading.Lock()
        self._running_agents = {}
        self._session_key_for_source = lambda _source: KEY
        self._build_process_event_source = lambda _evt: self.src
        self._resolve_injection_adapter = lambda _name, source=None: self.adapter
        self._completion_delivery_identity = GatewayNotificationsMixin._completion_delivery_identity
        self._self_post_api_server = AsyncMock(return_value=True)
        self.inject = types.MethodType(GatewayNotificationsMixin._inject_watch_notification, self)

    async def _handle(self, event):
        self.woken.append(event.text)
        self.events.append(event)
        event._gateway_accepted = True


@pytest.mark.asyncio
async def test_ordinary_hermes_agent_keeps_the_existing_text_wake():
    host = Host(types.SimpleNamespace(api_mode="chat_completions", session_id="sess-1"))
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert len(host.woken) == 1 and host.woken[0].startswith("[IMPORTANT")


class NativeSession:
    def __init__(self, fate):
        self.fate, self.sent = fate, []

    def send(self, text, *, external=False):
        self.sent.append((text, external))
        return self.fate


@pytest.fixture
def native_agent(monkeypatch):
    import agent.agent_runtime as nr

    class Native(nr.AgentRuntime):
        name = api_mode = "native_probe"
        session_attr = "_probe_session"

        def eligible(self, provider, requested_provider=""):
            return True

        def send(self, agent, text, *, external=False):
            return agent._probe_session.send(text, external=external)

    monkeypatch.setitem(nr._REGISTRY, "native_probe", Native())
    return lambda fate, session_id="sess-1": types.SimpleNamespace(
        api_mode="native_probe", session_id=session_id, _probe_session=NativeSession(fate))


@pytest.mark.asyncio
@pytest.mark.parametrize("fate", [Fate.DELIVERED, Fate.QUEUED])
async def test_a_running_native_turn_takes_the_completion_as_non_user_input_and_no_wake_follows(native_agent, fate):
    agent = native_agent(fate)
    host = Host(agent)
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert agent._probe_session.sent == [("[IMPORTANT: finished]", True)] and host.woken == []
    assert await host.inject("[WORKER sa-0]\nnearly there", evt(type="worker_message", event_id="e-1")) is True
    assert agent._probe_session.sent[-1] == ("[WORKER sa-0]\nnearly there", True) and host.woken == []


@pytest.mark.asyncio
async def test_a_native_session_with_no_turn_to_join_keeps_the_text_wake(native_agent):
    agent = native_agent(Fate.MISSED)
    host = Host(agent)
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert len(agent._probe_session.sent) == 1 and len(host.woken) == 1


@pytest.mark.asyncio
async def test_a_completion_pinned_to_another_conversation_never_enters_the_live_one(native_agent):
    agent = native_agent(Fate.QUEUED, session_id="sess-2")
    host = Host(agent)
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert agent._probe_session.sent == [] and len(host.woken) == 1


@pytest.mark.asyncio
async def test_a_running_ordinary_hermes_turn_takes_a_delegation_but_keeps_the_text_wake_for_a_process():
    held = []
    agent = types.SimpleNamespace(api_mode="chat_completions", session_id="sess-1", _turn_running=True,
                                  queue_external=held.append)
    host = Host(agent)
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert held == ["[IMPORTANT: finished]"] and host.woken == []
    process = evt(type="completion", delegation_id=None, session_id="proc-1", started_at=1.0)
    assert await host.inject("[IMPORTANT: exited]", process) is True
    assert held == ["[IMPORTANT: finished]"] and len(host.woken) == 1


@pytest.mark.asyncio
async def test_external_text_a_turn_hands_back_wakes_the_session_as_an_internal_notice(native_agent):
    agent = native_agent(Fate.QUEUED)
    host = Host(agent)
    host._inject_watch_notification = host.inject
    wake = types.MethodType(GatewayBusySessionMixin._wake_for_leftover_external, host)
    await wake({"pending_external": "job finished", "pending_steer": "use postgres"}, KEY)
    assert agent._probe_session.sent == [], "the turn it missed is over; this is the host's wake"
    assert len(host.woken) == 1 and "job finished" in host.woken[0] and "use postgres" not in host.woken[0]
    assert host.events[0].internal is True


@pytest.mark.asyncio
async def test_handed_back_text_names_the_conversation_the_session_authority_will_admit_it_to(native_agent):
    """The durable FIFO refuses an automation row with no ``gateway_session_id``, and the text was then dropped."""
    host = Host(native_agent(Fate.QUEUED))
    host._inject_watch_notification = host.inject
    wake = types.MethodType(GatewayBusySessionMixin._wake_for_leftover_external, host)
    await wake({"pending_external": "job finished", "session_id": "sess-1"}, KEY)
    assert host.events[0].metadata["gateway_session_id"] == "sess-1"


def test_each_handed_back_text_is_its_own_producer_to_the_session_authority():
    identity = GatewayNotificationsMixin._completion_delivery_identity
    first, second = ({"type": "pending_external", "external_id": key} for key in "ab")
    assert identity(first) is not None and identity(first) != identity(second)


@pytest.mark.asyncio
async def test_a_turn_with_nothing_handed_back_wakes_nothing():
    host = Host()
    wake = types.MethodType(GatewayBusySessionMixin._wake_for_leftover_external, host)
    await wake({"final_response": "ok"}, KEY)
    await wake(None, KEY)
    assert host.woken == []


@pytest.mark.asyncio
async def test_a_replayed_completion_reaches_the_turn_once_and_stays_acknowledged(native_agent):
    """The route is at-least-once and ``send`` carries no event id: the session remembers what it already took."""
    agent = native_agent(Fate.QUEUED)
    session, host = agent._probe_session, Host(agent)
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert len(session.sent) == 1 and host.woken == []
    assert await host.inject("[IMPORTANT: finished]", evt(delegation_id="deleg-2")) is True
    assert len(session.sent) == 2
