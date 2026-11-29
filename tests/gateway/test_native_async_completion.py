"""A finished background task reaches a live native session as automated input, through the existing completion route.

The consumer is ``_inject_watch_notification`` (the async-delegation / process completion path every push adapter
shares). Real pieces: that method, ``offer_native_async_event``, the runtime ABC dispatch, a real
``CodexAppServerSession`` (scripted app-server; the Claude Code plugin's suite runs its ``ClaudeCodeSession`` half), TurnRunner's callback wiring and a real session authority's
event stream. What changes is only WHO takes the event: a runtime that accepts it short-circuits the session-FIFO
text wake; everything it does not accept (ordinary Hermes, a messaging chat's idle session, a pinned-elsewhere event,
a closed session, the stateless API route) stays exactly the old path. Accepted is not consumed, not delivered.
"""
import asyncio
import threading
import types
from unittest.mock import AsyncMock

import pytest

from agent.runtime_async_events import AsyncOutcome, event_text
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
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
        self.woken = []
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
        event._gateway_accepted = True


@pytest.mark.asyncio
async def test_ordinary_hermes_agent_keeps_the_existing_text_wake():
    host = Host(types.SimpleNamespace(api_mode="chat_completions", session_id="sess-1"))
    assert await host.inject("[IMPORTANT: finished]", evt()) is True
    assert len(host.woken) == 1 and host.woken[0].startswith("[IMPORTANT")
