"""GPT-Live direct (``voice_backend: direct``): the gateway opens the voice session with Hermes's own openai-codex
login (faked here: no real credential is read), answers the consumer's WebRTC offer and runs the call's sideband."""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import gpt_live_direct as d
from tests.gateway.test_matrix_rtc import PEER, ROOM

FAKE_JWT = "x." + base64.urlsafe_b64encode(json.dumps(
    {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-1"}}).encode()).decode().rstrip("=") + ".y"
CREDS = {"api_key": FAKE_JWT, "base_url": "https://chatgpt.com/backend-api/codex"}


class _Resp:
    def __init__(self, status, text, headers):
        self.status, self._text, self.headers = status, text, headers

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class _WS:
    def __init__(self, incoming=()):
        self.sent, self.incoming, self.closed = [], list(incoming), False

    async def send_str(self, data):
        self.sent.append(json.loads(data))

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.incoming:
            raise StopAsyncIteration
        return SimpleNamespace(data=json.dumps(self.incoming.pop(0)))

    async def close(self):
        self.closed = True


class _Http:
    def __init__(self, status=201, ws=None):
        self.posts, self.ws_calls, self.status, self.ws = [], [], status, ws or _WS()

    def post(self, url, json=None, headers=None):
        self.posts.append((url, json, headers))
        if self.status >= 300:
            return _Resp(self.status, '{"error": {"type": "usage_limit_reached", "message": "limit"}}', {})
        return _Resp(201, "v=0\r\nanswer", {"Location": "/v1/live/rtc_abc123"})

    async def ws_connect(self, url, headers=None):
        self.ws_calls.append((url, headers))
        return self.ws

    async def close(self):
        pass


def _direct(http):
    return d.DirectGptLive(http_factory=lambda: http, credentials=lambda: dict(CREDS))


def test_the_call_is_created_as_codex_does_with_hermes_own_login():
    http = _Http()
    live = _direct(http)
    answer = asyncio.run(live.create_call("v=0\r\noffer", "Be brief.", memory="Alex asked about the disk earlier."))
    (url, body, headers), = http.posts
    assert answer.startswith("v=0") and live.call_id == "rtc_abc123"
    assert url == "https://chatgpt.com/backend-api/codex/realtime/calls?intent=quicksilver&architecture=avas"
    assert body["sdp"] == "v=0\r\noffer" and body["session"]["instructions"] == "Be brief."
    assert body["session"]["delegation"] == {"type": "client"} and body["session"]["model"] == d.DEFAULT_MODEL
    assert body["session"]["initial_items"] == [{"type": "message", "role": "developer", "content": [
        {"type": "input_text", "text": "Alex asked about the disk earlier."}]}]
    assert headers["Authorization"] == f"Bearer {FAKE_JWT}" and headers["ChatGPT-Account-ID"] == "acct-1"
    assert headers["openai-alpha"] == "quicksilver=v2" and headers["originator"] == "hermes-agent" and headers["x-session-id"]
    asyncio.run(live.connect_sideband())
    assert http.ws_calls[0][0] == "wss://api.openai.com/v1/live/rtc_abc123"


def test_a_refused_call_names_the_reason_never_the_credential():
    live = _direct(_Http(status=429))
    with pytest.raises(d.DirectLiveError) as err:
        asyncio.run(live.create_call("v=0", "x"))
    assert "429" in str(err.value) and "usage_limit_reached" in str(err.value) and FAKE_JWT not in str(err.value)


def test_the_interface_maps_onto_v3_events_in_500_byte_chunks():
    http = _Http()
    live = _direct(http)
    asyncio.run(live.create_call("v=0", "Base."))
    asyncio.run(live.connect_sideband())
    asyncio.run(live.commentary("dl-1", "é" * 400))  # 800 bytes
    asyncio.run(live.thinking("progress", delegation_id="dl-1"))
    asyncio.run(live.thinking('{"type": "matrix_text"}'))
    asyncio.run(live.opening("Hi Alex, about the disk."))
    asyncio.run(live.instructions_append("Speak slowly."))
    sent = http.ws.sent
    assert [(e["type"], e.get("channel")) for e in sent] == [
        ("delegation.context.append", "commentary"), ("delegation.context.append", "commentary"),
        ("delegation.context.append", None), ("session.context.append", None),
        ("session.context.append", "speakable"), ("session.update", None)]
    assert all(len(e["content"][0]["text"].encode()) <= 500 for e in sent[:5])
    assert sent[4]["content"][0]["text"] == "Hi Alex, about the disk."
    assert sent[-1]["session"]["instructions"] == "Base.\n\nSpeak slowly."
    assert not hasattr(live, "cancel")


def test_no_memory_means_no_startup_items():
    assert "initial_items" not in d.session_json("Base.")


def test_sideband_events_become_the_interfaces_events():
    assert d.normalize({"type": "turn.done", "turn": {"role": "user", "transcript": " hi "}}) == {
        "type": "transcript", "role": "user", "text": "hi", "id": ""}
    assert d.normalize({"type": "delegation.created", "item": {"type": "delegation", "target": "client", "id": "dl-9",
                        "content": [{"type": "input_text", "text": "check the disk"}]}}) == {
        "type": "delegation", "id": "dl-9", "text": "check the disk"}
    assert d.normalize({"type": "output_audio.delta", "audio": "AAA"}) is None
    assert d.normalize({"type": "error", "error": {"message": "bad"}}) == {"type": "error", "message": "bad"}


class _FakeDirect:
    def __init__(self, events):
        self._events, self.commentaries, self.thoughts, self.closed = list(events), [], [], False

    async def create_call(self, offer, instructions, memory=""):
        self.offer, self.memory, self.openings = offer, memory, []
        return "v=0 answer"

    async def opening(self, text):
        self.openings.append(text)

    async def connect_sideband(self):
        pass

    async def events(self):
        for event in self._events:
            yield event
            await asyncio.sleep(0)
        await asyncio.sleep(3600)

    async def commentary(self, delegation_id, text):
        self.commentaries.append((delegation_id, text))

    async def thinking(self, text, delegation_id=None):
        self.thoughts.append((delegation_id, text))

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_the_service_runs_the_call_through_the_gateway_held_session():
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    delivered, recorded, to_consumer = [], [], []

    class Host:
        async def _rtc_deliver_voice_request(self, room_id, user_id, text, **kw):
            delivered.append((text, kw["request_id"]))

        async def _rtc_record_utterance(self, *args):
            recorded.append(args)

        async def _is_dm_room(self, room_id):
            return True

    svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
    svc.dispatch_authorized = lambda room_id: True
    svc._participants = lambda call: []
    svc.joined[ROOM] = {"@kip:example.org", PEER}
    fake = _FakeDirect([{"type": "transcript", "role": "user", "text": "check the disk", "id": "t1"},
                        {"type": "delegation", "id": "dl-1", "text": "check the disk"}])
    svc._direct_factory = lambda: fake
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on")
    consumer = call.consumer = SimpleNamespace()

    async def send_consumer(call, message):
        to_consumer.append(message)
    svc._send_consumer = send_consumer
    await svc._direct_open(call, consumer, "v=0 offer")
    await asyncio.sleep(0.05)
    assert to_consumer == [{"type": "answer", "sdp": "v=0 answer"}] and fake.offer == "v=0 offer"
    assert recorded == [(ROOM, call.call_id, "user", "check the disk", "t1")]
    ((text, request_id),) = delivered
    assert text == "check the disk"
    assert svc.note_reply(request_id, "Checking.") and svc.note_reply(request_id, "About 15 GB free.")
    svc.note_turn_complete(request_id, True)
    await asyncio.sleep(0.05)
    assert fake.thoughts == [("dl-1", "Checking."), ("dl-1", "About 15 GB free.")]
    assert fake.commentaries == [("dl-1", "About 15 GB free.")]  # Kip's answer, voiced in the model's words
    svc.note_held_message(ROOM, {"id": "$e", "sender": PEER, "name": "Alex", "text": "lunch?", "truncated": False})
    await asyncio.sleep(0.05)
    assert json.loads(fake.thoughts[-1][1]) == {"type": "matrix_text", "from": "Alex", "preview": "lunch?",
                                                "truncated": False} and fake.thoughts[-1][0] is None
    for task in call.tasks:
        task.cancel()
    await svc._release(call)
    assert fake.closed and call.direct is None


@pytest.mark.asyncio
async def test_a_refused_request_settles_with_a_structured_status_on_the_direct_session():
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    svc.dispatch_authorized = lambda room_id: False
    call = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on")
    call.direct = _FakeDirect([])
    await svc._handoff(call, "delete everything", "dl-2")
    assert call.direct.commentaries == [("dl-2", json.dumps({"status": "failed", "error": "not_authorized"}))]


def test_the_only_backend_is_gpt_live_direct_behind_the_interface():
    from plugins.platforms.matrix.rtc import voice_backend
    from plugins.platforms.matrix.rtc.service import RTCConfig
    assert RTCConfig.from_env({}).voice_backend == voice_backend.DEFAULT_BACKEND == "gpt-live-direct"
    assert set(voice_backend.BACKENDS) == {"gpt-live-direct"}
    assert isinstance(voice_backend.create("gpt-live-direct"), d.DirectGptLive)
    with pytest.raises(KeyError):
        voice_backend.create("talk")
