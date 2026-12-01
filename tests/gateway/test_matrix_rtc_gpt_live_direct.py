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
    answer = asyncio.run(live.open("Be brief.", memory="Alex asked about the disk earlier.", opening="Hi, about the disk.",
                                   offer_sdp="v=0\r\noffer"))
    (url, body, headers), = http.posts
    assert answer.startswith("v=0") and live.call_id == "rtc_abc123"
    assert url == "https://chatgpt.com/backend-api/codex/realtime/calls?intent=quicksilver&architecture=avas"
    assert body["sdp"] == "v=0\r\noffer" and body["session"]["instructions"] == "Be brief."
    assert body["session"]["delegation"] == {"type": "client"} and body["session"]["model"] == d.DEFAULT_MODEL
    assert body["session"]["initial_items"] == [{"type": "message", "role": "developer", "content": [
        {"type": "input_text", "text": "Alex asked about the disk earlier.\n\nsuggested opening: Hi, about the disk.\n\n"
                                       "Speak first: greet the caller now, before they say anything, with the suggested "
                                       "opening in your own words. If they speak first, answer them instead."}]}]
    assert headers["Authorization"] == f"Bearer {FAKE_JWT}" and headers["ChatGPT-Account-ID"] == "acct-1"
    assert headers["openai-alpha"] == "quicksilver=v2" and headers["originator"] == "hermes-agent" and headers["x-session-id"]
    assert http.ws_calls[0][0] == "wss://api.openai.com/v1/live/rtc_abc123"


def test_a_refused_call_names_the_reason_never_the_credential():
    live = _direct(_Http(status=429))
    with pytest.raises(d.DirectLiveError) as err:
        asyncio.run(live.open("x", offer_sdp="v=0"))
    assert "429" in str(err.value) and "usage_limit_reached" in str(err.value) and FAKE_JWT not in str(err.value)


def test_the_interface_maps_onto_v3_events_in_500_byte_chunks():
    http = _Http()
    live = _direct(http)
    asyncio.run(live.open("Base.", offer_sdp="v=0"))
    asyncio.run(live.commentary("dl-1", "é" * 400))  # 800 bytes
    asyncio.run(live.thinking("progress", delegation_id="dl-1"))
    asyncio.run(live.notify('{"type": "matrix_text"}'))
    sent = http.ws.sent
    # Kip's answer and a text that arrived are spoken (speakable); delegation progress is quiet (commentary).
    assert [(e["type"], e.get("channel")) for e in sent] == [
        ("delegation.context.append", "speakable"), ("delegation.context.append", "speakable"),
        ("delegation.context.append", "commentary"), ("session.context.append", "speakable")]
    assert all(len(e["content"][0]["text"].encode()) <= 500 for e in sent)
    for gone in ("opening", "instructions_append", "cancel", "create_call", "connect_sideband"):
        assert not hasattr(live, gone)
    with pytest.raises(d.Unsupported):
        asyncio.run(live.send_audio(b"\0\0"))


def test_no_brief_means_no_startup_items():
    assert "initial_items" not in d.session_json("Base.")


def _startup(**open_kw):
    http = _Http()
    asyncio.run(_direct(http).open("Base.", offer_sdp="v=0", **open_kw))
    (_url, body, _headers), = http.posts
    items = body["session"].get("initial_items")
    if items is None:
        return None
    (item,) = items
    (part,) = item["content"]  # one developer message, one input_text part (as GPT-Live documents a greeting)
    assert item["role"] == "developer" and part["type"] == "input_text"
    return part["text"]


def test_a_fresh_call_asks_the_voice_to_greet_first():
    assert _startup(opening="Hi!").endswith("Speak first: greet the caller now, before they say anything, with the "
                                            "suggested opening in your own words. If they speak first, answer them "
                                            "instead.")
    assert _startup(welcome=True) == ("brief: missing\n\nSpeak first: greet the caller now, before they say anything. "
                                      "If they speak first, answer them instead.")


def test_no_greeting_is_asked_for_a_resumed_call_or_a_brief_without_an_opening():
    assert "Speak first" not in _startup(memory="m", opening="Hi!", resume="user: hello")
    assert _startup(memory="We were on the disk.") == "We were on the disk."
    assert _startup() is None


def test_sideband_events_become_the_interfaces_events():
    assert d.normalize({"type": "turn.done", "turn": {"role": "user", "transcript": " hi "}}) == {
        "type": "transcript", "role": "user", "text": "hi", "id": ""}
    assert d.normalize({"type": "delegation.created", "item": {"type": "delegation", "target": "client", "id": "dl-9",
                        "content": [{"type": "input_text", "text": "check the disk"}]}}) == {
        "type": "delegation", "id": "dl-9", "text": "check the disk", "spoken": True}  # the caller's own words
    assert d.normalize({"type": "output_audio.delta", "audio": "AAA"}) is None
    assert d.normalize({"type": "error", "error": {"message": "bad"}}) == {"type": "error", "message": "bad"}


class _FakeDirect:
    def __init__(self, events):
        self._events, self.commentaries, self.thoughts, self.closed = list(events), [], [], False
        self.notified = []

    MEDIA = "webrtc"

    async def open(self, instructions, memory="", opening="", offer_sdp="", welcome=False, resume=None):
        self.offer, self.memory, self.opening = offer_sdp, memory, opening
        return "v=0 answer"

    async def events(self):
        for event in self._events:
            yield event
            await asyncio.sleep(0)
        await asyncio.sleep(3600)

    async def commentary(self, delegation_id, text):
        self.commentaries.append((delegation_id, text))

    async def thinking(self, text, delegation_id=None):
        self.thoughts.append((delegation_id, text))

    async def notify(self, text):
        self.notified.append(text)

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_the_service_runs_the_call_through_the_gateway_held_session():
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    delivered, recorded, to_consumer = [], [], []

    class Host:
        async def _rtc_deliver_voice_request(self, room_id, user_id, text, **kw):
            delivered.append((text, kw["request_id"], kw.get("spoken")))

        async def _rtc_record_utterance(self, *args):
            recorded.append(args)

        async def _is_dm_room(self, room_id):
            return True

    svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
    svc.dispatch_authorized = lambda room_id: True
    svc._participants = lambda call: []
    svc.joined[ROOM] = {"@kip:example.org", PEER}
    fake = _FakeDirect([{"type": "transcript", "role": "user", "text": "check the disk", "id": "t1"},
                        {"type": "delegation", "id": "dl-1", "text": "check the disk", "spoken": True}])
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
    ((text, request_id, spoken),) = delivered
    assert text == "check the disk" and spoken is True  # the adapter takes it as the caller's words
    assert svc.note_reply(request_id, "Checking.") and svc.note_reply(request_id, "About 15 GB free.")
    svc.note_turn_complete(request_id, True)
    await asyncio.sleep(0.05)
    assert fake.thoughts == [("dl-1", "Checking."), ("dl-1", "About 15 GB free.")]
    assert fake.commentaries == [("dl-1", "About 15 GB free.")]  # Kip's answer, voiced in the model's words
    svc.note_held_message(ROOM, {"id": "$e", "sender": PEER, "name": "Alex", "kind": "text", "text": "lunch?\nat one"})
    await asyncio.sleep(0.05)
    assert [json.loads(t) for t in fake.notified] == [{"type": "matrix_text", "from": "Alex", "text": "lunch?\nat one"}]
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


def test_phonic_is_the_default_of_two_backends_behind_the_interface():
    from plugins.platforms.matrix.rtc import voice_backend
    from plugins.platforms.matrix.rtc.service import RTCConfig
    assert RTCConfig.from_env({}).voice_backend == voice_backend.DEFAULT_BACKEND == "phonic"
    assert set(voice_backend.BACKENDS) == {"phonic", "gpt-live-direct"} and "codex-app-server" in voice_backend.PROVIDERS
    live = voice_backend.create("gpt-live-direct")
    assert isinstance(live, d.DirectGptLive) and live.model == "gpt-live-1.1-codex"
    assert voice_backend.media("gpt-live-direct") == "webrtc" and voice_backend.media("phonic") == "pcm"
    with pytest.raises(KeyError):
        voice_backend.create("talk")


def test_a_chosen_voice_goes_into_the_session_and_none_leaves_the_accounts():
    """The per-session field Codex sent on this call until e2c31f625a (#63810): session.audio.output.voice."""
    assert d.session_json("Base.", voice="maple")["audio"] == {"output": {"voice": "maple"}}
    assert "audio" not in d.session_json("Base.")
    http = _Http()
    live = d.DirectGptLive(http_factory=lambda: http, credentials=lambda: dict(CREDS), voice="cove")
    asyncio.run(live.open("Be brief.", offer_sdp="v=0"))
    assert http.posts[0][1]["session"]["audio"]["output"]["voice"] == "cove"


def test_the_account_voice_list_is_read_with_hermess_codex_login_and_reads_empty_when_unreachable(monkeypatch):
    monkeypatch.setattr(d, "_hermes_codex_credentials", lambda: {"api_key": "tok",
                                                                 "base_url": "http://127.0.0.1:9/backend-api/codex"})
    url, key, fetch = d.voice_catalog()
    assert url == "http://127.0.0.1:9/backend-api/settings/voices?voice_mode=wingman" and key == "tok"
    assert fetch() == []  # nothing listens there: no list, so the cache (or Codex's built-in list) answers


@pytest.mark.asyncio
async def test_a_text_given_to_a_voice_that_cannot_be_woken_stays_unread_for_kip():
    """V3 client delegation has no response request (live 2026-11-28: ``response.create`` -> "requires a session with
    Responses delegation"), and GPT-Live did not speak about a speakable text unprompted: the text is context for the
    voice, but it is not read or counted as handled; it comes back to Kip (next hand-over or the hang-up)."""
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    assert d.DirectGptLive.NOTIFY_WAKES is False
    from plugins.platforms.matrix.rtc.phonic import PhonicVoice
    assert PhonicVoice.NOTIFY_WAKES is True
    delivered = []

    class Host:
        async def _rtc_text_delivered(self, *args):
            delivered.append(args)

    for wakes in (False, True):
        svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
        fake = _FakeDirect([])
        fake.NOTIFY_WAKES = wakes
        call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on")
        call.direct = fake
        svc.note_held_message(ROOM, {"id": "$t", "sender": PEER, "name": "Alex", "kind": "text", "text": "lunch?"})
        await asyncio.sleep(0.05)
        assert len(fake.notified) == 1  # the voice has it either way
        assert len(delivered) == (1 if wakes else 0)


def test_a_sideband_that_never_connects_fails_the_open_within_its_bound(monkeypatch):
    """Live 2026-11-28 (fixture call P1): the call was created, then the sideband connect hung for the whole call, so
    the consumer never got an answer and nothing closed the session. Opening is bounded; a hung step fails it."""
    class _Hung(_Http):
        async def ws_connect(self, url, headers=None):
            await asyncio.sleep(3600)

    monkeypatch.setattr(d, "OPEN_TIMEOUT_S", 0.05)
    live = _direct(_Hung())
    with pytest.raises(d.DirectLiveError, match="did not open"):
        asyncio.run(live.open("Be brief.", offer_sdp="v=0"))
    asyncio.run(live.close())
