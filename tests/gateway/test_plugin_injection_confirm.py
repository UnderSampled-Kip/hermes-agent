"""``inject_message(confirm=True)``: a route that cannot take the turn answers False, not a scheduling receipt."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.run import GatewayRunner


def _gateway(dispatch):
    runner = GatewayRunner.__new__(GatewayRunner)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    runner._gateway_loop, runner._running, runner._background_tasks = loop, True, set()
    runner._plugin_session_key_admissible = lambda *a, **k: True
    runner._dispatch_plugin_message_injection = dispatch
    return runner, loop, thread


def _close(loop, thread):
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.mark.parametrize("confirm,expected", [(False, True), (True, False)])
def test_a_refused_dispatch_is_only_visible_when_asked_for(confirm, expected):
    async def refused(**_kw):
        return False
    runner, loop, thread = _gateway(refused)
    try:
        answer = runner._schedule_plugin_message_injection(content="x", plugin_id="p", session_key="k", confirm=confirm)
    finally:
        _close(loop, thread)
    assert answer is expected


def test_a_dispatch_that_took_it_answers_true():
    async def taken(**_kw):
        return True
    runner, loop, thread = _gateway(taken)
    try:
        assert runner._schedule_plugin_message_injection(content="x", plugin_id="p", session_key="k", confirm=True) is True
    finally:
        _close(loop, thread)
