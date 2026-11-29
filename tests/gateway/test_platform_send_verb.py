"""``platform-send``: a process outside the gateway sends through the gateway's own Matrix client."""
import asyncio
import json
from types import SimpleNamespace

from gateway.config import Platform
from gateway.control_socket import GatewayControlServer, _MAX_REQUEST_BYTES, request_platform_send
from gateway.run_platform_send_verb import platform_send_verb


class _Adapter:
    is_connected = True

    def __init__(self, ok=True):
        self.ok = ok
        self.sent = []

    async def send(self, chat_id, content, metadata=None):
        self.sent.append((chat_id, content, metadata, asyncio.get_running_loop()))
        return SimpleNamespace(success=self.ok, message_id="$event" if self.ok else None, error=None if self.ok else "boom")


def _runner(adapter):
    profiles = {}

    def resolve(platform, profile):
        profiles[platform] = profile
        return adapter
    return SimpleNamespace(_authorization_adapter=resolve, resolved=profiles)


def _params(**overrides):
    return {"platform": "matrix", "profile": "default", "chat_id": "!room:example.org", "message": "hello",
            "thread_id": None, "media_files": [], **overrides}


def test_send_crosses_the_real_socket_and_runs_on_the_gateway_loop(tmp_path):
    adapter = _Adapter()

    async def scenario():
        loop = asyncio.get_running_loop()
        runner = _runner(adapter)
        server = GatewayControlServer(tmp_path, verb_handlers={"platform-send": platform_send_verb(runner, loop)})
        assert await server.start()
        try:
            answer = await asyncio.to_thread(request_platform_send, tmp_path, _params(thread_id="$root"))
        finally:
            await server.stop()
        assert answer == {"handled": True, "result": {
            "success": True, "platform": "matrix", "chat_id": "!room:example.org", "message_id": "$event"}}
        chat_id, content, metadata, send_loop = adapter.sent[0]
        assert (chat_id, content, metadata) == ("!room:example.org", "hello", {"thread_id": "$root"})
        assert send_loop is loop
        assert runner.resolved == {Platform.MATRIX: "default"}
    asyncio.run(scenario())


def test_largest_matrix_chunk_fits_a_control_request():
    from plugins.platforms.matrix.adapter import DEFAULT_MAX_MESSAGE_LENGTH
    request = json.dumps({"params": _params(message="🦊" * DEFAULT_MAX_MESSAGE_LENGTH)})
    assert len(request.encode()) < _MAX_REQUEST_BYTES


def test_gateway_without_a_connected_client_declines(tmp_path):
    """Declining lets the caller decide; the crypto-store claim stops it racing a reconnect."""
    async def scenario():
        loop = asyncio.get_running_loop()
        for adapter in (None, SimpleNamespace(is_connected=False)):
            verb = platform_send_verb(_runner(adapter), loop)
            assert (await asyncio.to_thread(verb, _params()))["handled"] is False
        assert (await asyncio.to_thread(platform_send_verb(_runner(_Adapter()), loop), _params(platform="irc")))["handled"] is False
    asyncio.run(scenario())


def test_failed_send_is_answered_not_declined():
    """A declined send may be retried by a fallback; a failed one might already be in the room."""
    async def scenario():
        verb = platform_send_verb(_runner(_Adapter(ok=False)), asyncio.get_running_loop())
        answer = await asyncio.to_thread(verb, _params())
        assert answer["handled"] is True
        assert "boom" in answer["result"]["error"]
    asyncio.run(scenario())
