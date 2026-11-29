"""Call control runs on the gateway's own event loop.

The matrix_call tool runs in the agent's tool thread. ``model_tools._run_async`` gives such code a fresh worker
loop, but the RTC service owns loop-bound state (the mautrix client, its aiohttp session, asyncio locks), and
running it there failed with "Timeout context manager should be used inside a task" and left a session bound to
the dead worker loop, breaking every later call. The tool must dispatch onto the gateway loop
(``_dispatch_on_gateway_loop``, as send_message does); the service refuses a foreign loop before touching state.
"""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_matrix_rtc import PEER, ROOM


class _Rtc:
    def __init__(self):
        self.loops = []

    async def start_call(self, room_id, *, requested_by, **brief):
        self.loops.append(asyncio.get_running_loop())
        return {"state": "calling", "direction": "outgoing", "mode": "matrix_2_0", "ended_reason": ""}

    async def hangup(self, room_id, *, requested_by):
        self.loops.append(asyncio.get_running_loop())
        return {"state": "ended", "direction": "outgoing", "mode": "matrix_2_0", "ended_reason": "hung up"}

    def status(self, room_id):
        return None


def _gateway_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return loop, thread


def test_matrix_call_runs_start_and_hangup_on_the_gateway_loop(monkeypatch):
    import plugins.platforms.matrix.tools as T
    import tools.send_message_tool as smt
    loop, thread = _gateway_loop()
    try:
        rtc = _Rtc()
        runner = SimpleNamespace(_gateway_loop=loop)
        adapter = SimpleNamespace(_rtc=rtc)
        monkeypatch.setattr(smt, "_live_adapter", lambda platform, **kw: (runner, adapter))
        env = {"HERMES_SESSION_PLATFORM": "matrix", "HERMES_SESSION_CHAT_ID": ROOM, "HERMES_SESSION_USER_ID": PEER}
        monkeypatch.setattr(T, "get_session_env", lambda name, default="": env.get(name, default))
        T._call_starts.clear()
        out = json.loads(T.matrix_call({"action": "start"}))
        assert out["state"] == "calling"
        json.loads(T.matrix_call({"action": "hangup"}))
        assert rtc.loops == [loop, loop]  # never a throwaway worker loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(2)
        loop.close()


@pytest.mark.asyncio
async def test_the_call_service_refuses_a_foreign_loop_before_touching_state():
    from plugins.platforms.matrix.rtc.service import CallError
    from tests.gateway.test_matrix_rtc import _review_service
    host, svc, consumers = _review_service()
    svc.bind_loop(asyncio.get_running_loop())

    def elsewhere():
        async def go():
            with pytest.raises(CallError, match="gateway loop"):
                await svc.start_call(ROOM, requested_by=PEER)
        asyncio.run(go())

    t = threading.Thread(target=elsewhere)
    t.start()
    t.join(5)
    assert ROOM not in svc.calls and svc._http is None


@pytest.mark.asyncio
async def test_a_failed_feature_probe_is_not_cached():
    from tests.gateway.test_matrix_rtc import _review_service
    host, svc, consumers = _review_service()
    calls = []

    async def request(method, path):
        calls.append(path)
        if len(calls) == 1:
            raise RuntimeError("network")
        return {"unstable_features": {"org.matrix.msc4354": True}}

    host._client.api = SimpleNamespace(request=request)
    assert await svc._sticky_supported() is False  # this time only
    assert await svc._sticky_supported() is True and len(calls) == 2
