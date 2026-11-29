"""Phonic behind the voice backend interface: a pcm backend whose STS socket the gateway holds.

The conversation starts with one ``config`` (instructions plus Kip's brief as the system prompt, the ``dig_in``
delegation tool, no forced opener); caller audio goes up in real-time 20 ms frames (silence when there is none);
Phonic's events become the interface's (word-by-word caller transcripts joined, the voice's spoken text, delegations);
results are ``tool_call_output``, quiet context ``add_system_message``; the 2 h cap ends the call with a structured
reason. The key never appears in an error.
"""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import phonic as P
from plugins.platforms.matrix.rtc.voice_backend import Unsupported

KEY = "phk_test_secret_value"


class _WS:
    """An aiohttp-style socket: scripted server messages, recorded client messages."""

    def __init__(self, script=(), close_code=1000):
        self.sent, self.closed, self.close_code = [], False, close_code
        self.q: asyncio.Queue = asyncio.Queue()
        for m in script:
            self.q.put_nowait(m)

    def feed(self, message):
        self.q.put_nowait(message)

    def end(self):
        self.q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        m = await self.q.get()
        if m is None:
            self.closed = True
            raise StopAsyncIteration
        return SimpleNamespace(data=json.dumps(m))

    async def send_str(self, data):
        self.sent.append(json.loads(data))

    async def close(self):
        self.closed = True

    def of(self, kind):
        return [m for m in self.sent if m["type"] == kind]


async def _async(value):
    return value


def _voice(ws, **kw):
    headers = {}

    async def connect(url, h):
        headers.update(h, url=url)
        return ws
    return P.PhonicVoice(connect=connect, api_key=lambda: KEY, **kw), headers


@pytest.mark.asyncio
async def test_the_conversation_starts_with_the_brief_and_kip_as_a_tool():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, headers = _voice(ws, model="phonic-1.1", voice="stella", speed=1.2, extra_session={"vad_threshold": 0.6})
    assert await voice.open("Persona.", memory="Disk is 212 GB free.", opening="Hi, about the disk.") == ""
    assert headers == {"Authorization": f"Bearer {KEY}", "url": "wss://api.phonic.ai/v1/sts/ws"}
    config = ws.sent[0]
    assert config["type"] == "config" and (config["model"], config["voice_id"]) == ("phonic-1.1", "stella")
    assert config["system_prompt"] == "Persona.\n\nDisk is 212 GB free.\n\nsuggested opening: Hi, about the disk."
    assert (config["input_format"], config["output_format"]) == ("pcm_24000", "pcm_24000")
    # The unified speed is Phonic's audio_speed; the passthrough goes in as given; nothing else is set by us, so
    # Phonic applies its own defaults (its 2 h cap among them).
    assert config["audio_speed"] == 1.2 and config["vad_threshold"] == 0.6 and "max_conversation_duration_sec" not in config
    # With a suggested opening the model writes its own welcome; mid-call silence gets one long, model-written poke.
    assert config["generate_welcome_message"] is True
    assert config["no_input_poke_sec"] == P.MIDCALL_POKE_S == 45 and config["generate_no_input_poke_text"] is True
    tool, remember, hang_up, quiet = config["tools"]
    assert hang_up["tool_schema"]["function"]["name"] == "hang_up"  # the voice's own hang-up (test_matrix_rtc_voice_hangup)
    assert quiet == {"type": "built_in", "name": "choose_not_to_respond", "tool_config": {"respond_after_sec": None}}
    assert tool["type"] == "custom_websocket" and tool["tool_schema"]["function"]["name"] == "dig_in"
    assert tool["tool_schema"]["function"]["strict"] is True and tool["allow_tool_chaining"] is False
    assert (tool["execution_mode"], tool["wait_for_response"], tool["tool_call_output_timeout_ms"]) == ("async", True, 180000)
    assert not ws.of("say") and not ws.of("generate_reply")  # nothing forces speech at pickup
    await voice.close()


@pytest.mark.asyncio
async def test_without_an_opening_the_voice_just_waits_for_the_caller():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    config = ws.sent[0]
    assert config["system_prompt"] == "Persona." and config["generate_welcome_message"] is False
    assert config["no_input_poke_sec"] == P.MIDCALL_POKE_S
    await voice.close()


@pytest.mark.asyncio
async def test_a_refusal_before_the_start_names_the_reason_never_the_key():
    ws = _WS([{"type": "error", "error": {"message": "invalid voice_id"}}])
    voice, _ = _voice(ws)
    with pytest.raises(P.PhonicError) as err:
        await voice.open("Persona.")
    assert "invalid voice_id" in str(err.value) and KEY not in str(err.value)
    voice2 = P.PhonicVoice(connect=None, api_key=lambda: "")
    with pytest.raises(P.PhonicError, match="PHONIC_API_KEY"):
        await voice2.open("Persona.")


@pytest.mark.asyncio
async def test_events_transcripts_delegation_and_audio():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    for m in [{"type": "conversation_created", "conversation_id": "conv_1"},
              {"type": "user_started_speaking"}, {"type": "input_text", "text": "Hello?"},
              {"type": "input_text", "text": "Ask"},
              {"type": "user_finished_speaking"}, {"type": "audio_chunk", "text": "", "audio": ""},
              {"type": "input_text", "text": "Kip."},  # a word can trail the end, after idle audio
              {"type": "assistant_started_speaking"},
              {"type": "audio_chunk", "text": "Hi Alex, ", "audio": base64.b64encode(b"\1\0" * 480).decode()},
              {"type": "audio_chunk", "text": "", "audio": base64.b64encode(bytes(960)).decode()},
              {"type": "audio_chunk", "text": "one moment.", "audio": ""},
              {"type": "assistant_finished_speaking"},
              {"type": "tool_call", "tool_call_id": "tc_1", "tool_name": "dig_in", "parameters": {"request": "check the disk"}},
              {"type": "assistant_started_speaking"}, {"type": "audio_chunk", "text": "So the disk", "audio": ""},
              {"type": "interrupted_response", "text": "So the"}]:
        ws.feed(m)
    ws.end()
    events = [e async for e in voice.events()]
    kinds = [(e["type"], e.get("role") or e.get("text") or len(e.get("pcm", b""))) for e in events]
    assert kinds == [("transcript", "user"), ("audio", 960), ("audio", 960), ("transcript", "assistant"),
                     ("delegation", "check the disk"), ("transcript", "assistant"), ("closed", 0)]
    assert events[0]["text"] == "Hello? Ask Kip." and events[3]["text"] == "Hi Alex, one moment."
    assert events[4]["id"] == "tc_1" and events[5]["text"] == "So the"  # what was actually spoken
    assert events[0]["id"] == "phonic-conv_1-1"
    await voice.close()


@pytest.mark.asyncio
async def test_results_quiet_context_and_paced_audio():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    await voice.commentary("tc_1", "212 GB free.")
    await voice.thinking('{"type": "matrix_text"}')
    with pytest.raises(Unsupported):
        await voice.thinking("progress", delegation_id="tc_1")
    await voice.send_audio(b"\2\0" * 480)
    await asyncio.sleep(0.07)
    assert ws.of("tool_call_output") == [{"type": "tool_call_output", "tool_call_id": "tc_1", "output": "212 GB free."}]
    assert ws.of("add_system_message") == [{"type": "add_system_message", "system_message": '{"type": "matrix_text"}'}]
    frames = [base64.b64decode(m["audio"]) for m in ws.of("audio_chunk")]
    assert len(frames) >= 3 and all(len(f) == 960 for f in frames)
    assert frames[0] == b"\2\0" * 480 and frames[1] == bytes(960)  # the caller's frame, then silence
    ws.sent.clear()
    await voice.send_audio(b"\5\0" * 480 * 6)  # 120 ms behind: drained three frames a tick
    await asyncio.sleep(0.05)
    frames = [base64.b64decode(m["audio"]) for m in ws.of("audio_chunk")]
    assert frames[:6] == [b"\5\0" * 480] * 6 and len(frames) <= 3 * 3 + 1
    await voice.close()


@pytest.mark.asyncio
async def test_the_two_hour_cap_ends_the_call_with_a_structured_reason():
    ws = _WS([{"type": "ready_to_start_conversation"}], close_code=P.CLOSE_DURATION_CAP)
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    ws.end()
    events = [e async for e in voice.events()]
    assert events[-1] == {"type": "closed", "reason": "voice_duration_cap"}
    await voice.close()


@pytest.mark.asyncio
async def test_the_service_relays_pcm_and_ends_on_the_backends_reason():
    """The gateway side of a pcm backend: connect names the media, the consumer's offer has no SDP, caller audio goes
    to the backend, the model's audio to the consumer, and the backend's close reason becomes the call's."""
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    to_consumer, ended = [], []

    class Voice:
        MEDIA = "pcm"

        def __init__(self):
            self.q, self.audio = asyncio.Queue(), b""

        async def open(self, instructions, memory="", opening="", offer_sdp="", welcome=False, resume=None):
            self.offer = offer_sdp
            return ""

        async def events(self):
            while True:
                event = await self.q.get()
                yield event

        async def send_audio(self, pcm):
            self.audio += pcm

        async def close(self):
            pass

    voice = Voice()
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    svc._direct_factory = lambda: voice
    svc._direct_factory.MEDIA = "pcm"
    assert svc._voice_media(None) == "pcm"
    call = svc.calls["!r"] = Call(room_id="!r", controller="@s:x", direction="incoming", state="active", voice="on")

    async def send_consumer(c, message):
        to_consumer.append(message)

    async def end(c, reason):
        ended.append(reason)
    svc._send_consumer, svc._end = send_consumer, end

    class Consumer:
        async def messages(self):
            yield {"type": "offer"}
            yield {"type": "audio", "pcm": base64.b64encode(b"\3\0" * 480).decode()}
            await asyncio.sleep(3600)
    call.consumer = consumer = Consumer()
    task = asyncio.ensure_future(svc._consume(call, consumer))
    await asyncio.sleep(0.05)
    assert voice.offer == "" and to_consumer == [{"type": "answer", "sdp": ""}] and voice.audio == b"\3\0" * 480
    voice.q.put_nowait({"type": "audio", "pcm": b"\4\0" * 480})
    voice.q.put_nowait({"type": "closed", "reason": "voice_duration_cap"})
    await asyncio.sleep(0.05)
    assert to_consumer[-1] == {"type": "audio", "pcm": base64.b64encode(b"\4\0" * 480).decode()}
    assert ended == ["voice_duration_cap"]
    task.cancel()
    for t in call.tasks:
        t.cancel()


@pytest.mark.asyncio
async def test_unset_settings_are_phonics_own_defaults_and_dig_in_is_the_voices_own_doing():
    from plugins.platforms.matrix.rtc import voice_backend
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice = voice_backend.create("phonic")  # nothing configured: only the model a session needs
    voice._connect, voice._api_key = (lambda url, h: _async(ws)), (lambda: KEY)
    await voice.open("Persona.")
    config = ws.sent[0]
    assert config["model"] == "phonic-1.1"
    assert not {"voice_id", "audio_speed", "turn_taking", "min_words_to_interrupt", "enable_assistant_backchannel",
                "assistant_backchannel_aggressiveness", "max_conversation_duration_sec"} & set(config)
    description = config["tools"][0]["tool_schema"]["function"]["description"]
    assert description.startswith("Reach your own deeper mind") and "think something through" in description
    assert "rather than guess" in description and "in the first person" in description and "Kip" not in description
    await voice.close()


@pytest.mark.asyncio
async def test_a_text_wakes_the_voice_at_the_next_gap_never_mid_utterance():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")

    async def seen(predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("not seen")

    ws.feed({"type": "user_started_speaking"})
    await seen(lambda: voice._user_speaking)
    await voice.notify('{"type": "matrix_text", "text": "lunch?"}')
    assert ws.of("add_system_message") and not ws.of("generate_reply")  # Alex is talking: wait
    ws.feed({"type": "user_finished_speaking"})
    ws.feed({"type": "assistant_started_speaking"})
    await seen(lambda: voice._voice_speaking)
    assert not ws.of("generate_reply")  # now the voice is answering him: still wait
    ws.feed({"type": "assistant_finished_speaking"})
    await seen(lambda: ws.of("generate_reply"))
    assert ws.of("generate_reply") == [{"type": "generate_reply"}]  # bare: the content and wording are the model's
    assert not ws.of("say")
    await asyncio.sleep(1.1)  # past the tail of the voice's last audio
    await voice.notify('{"type": "matrix_text", "text": "and milk"}')  # at a gap already: right away
    await seen(lambda: len(ws.of("generate_reply")) == 2)
    ws.feed({"type": "audio_chunk", "text": "", "audio": base64.b64encode(b"\1\0" * 480).decode()})  # talking, unmarked
    await seen(lambda: voice._voice_heard)
    await voice.notify('{"type": "matrix_text", "text": "and bread"}')
    await asyncio.sleep(0.1)
    assert len(ws.of("generate_reply")) == 2  # waits for the tail
    await seen(lambda: len(ws.of("generate_reply")) == 3)
    await voice.close()


@pytest.mark.asyncio
async def test_a_result_phonic_does_not_voice_is_asked_for_and_one_it_voices_is_left_alone(monkeypatch):
    """The 2026-11-25 call: three ``ask_kip`` (now ``dig_in``) results sat unspoken until the caller spoke. Phonic voices a result on
    its own (measured 0.24-0.66 s); one it has not started voicing after ``RESULT_GRACE_S`` is asked for, once."""
    from tests.waiting import async_wait_until
    monkeypatch.setattr(P, "RESULT_GRACE_S", 0.3)
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    await voice.commentary("call-1", "Seventeen times twenty-three is 391.")
    ws.feed({"type": "assistant_started_speaking"})  # Phonic voices it on its own
    await async_wait_until(lambda: voice._result_due == 0.0, timeout=5)
    await voice.commentary("call-2", "I've sent it.")  # this one Phonic leaves unspoken
    await async_wait_until(lambda: ws.of("generate_reply"), timeout=5)
    assert ws.of("generate_reply") == [{"type": "generate_reply"}]  # once, bare: the result is already in its context
    assert ws.of("tool_call_output")[0] == {"type": "tool_call_output", "tool_call_id": "call-1",
                                            "output": "Seventeen times twenty-three is 391."}
    await voice.close()


@pytest.mark.asyncio
async def test_a_result_is_not_asked_for_while_the_caller_is_saying_words(monkeypatch):
    from tests.waiting import async_wait_until
    monkeypatch.setattr(P, "RESULT_GRACE_S", 0.2)
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    await voice.commentary("call-1", "Done.")
    for word in ("wait", "one", "more", "thing"):  # the caller talks past the grace: Phonic answers after him
        ws.feed({"type": "input_text", "text": word})
        await async_wait_until(lambda w=word: voice._heard and voice._heard[-1] == w, timeout=5)
        await async_wait_until(lambda: __import__("time").monotonic() - voice._words_heard >= 0.15, timeout=5)
    assert not ws.of("generate_reply")
    await async_wait_until(lambda: ws.of("generate_reply"), timeout=5)  # he stopped and nothing came: asked for
    await voice.close()


@pytest.mark.asyncio
async def test_a_call_without_a_brief_gets_phonics_own_welcome():
    """2026-11-25 19:19: the brief failed, nothing opened the call and Alex heard silence. Without a brief (it failed or
    timed out) Phonic writes its own welcome, guided by the voice hint; without one and without that flag it waits."""
    for welcome, opening, expected in ((True, "", True), (False, "", False), (False, "Hi Alex.", True)):
        ws = _WS([{"type": "ready_to_start_conversation"}])
        voice, _ = _voice(ws)
        await voice.open("Persona.", opening=opening, welcome=welcome)
        assert ws.sent[0]["generate_welcome_message"] is expected, (welcome, opening)
        assert ws.sent[0]["system_prompt"].endswith("brief: missing") is welcome
        await voice.close()


def test_remember_is_dig_ins_quick_sibling_for_recall_instead_of_guessing():
    config = P.config_message(model="phonic-1.1", voice="", instructions="I", startup="", opening="none")
    dig_in, remember = config["tools"][0], config["tools"][1]
    function = remember["tool_schema"]["function"]
    assert function["name"] == "remember" and function["parameters"]["required"] == ["question"]
    for words in ("what we were doing", "what's pending", "whether something actually", "sentence or two",
                  "otherwise guess", "use dig_in instead"):
        assert words in function["description"]
    assert {k: v for k, v in remember.items() if k != "tool_schema"} == {k: v for k, v in dig_in.items() if k != "tool_schema"}


@pytest.mark.asyncio
async def test_a_remember_call_is_a_quick_delegation():
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    ws.feed({"type": "tool_call", "tool_name": "remember", "tool_call_id": "r1",
             "parameters": {"question": "Did the disk cleanup actually run?"}})
    ws.feed({"type": "tool_call", "tool_name": "dig_in", "tool_call_id": "d1", "parameters": {"request": "Run it."}})
    events = []
    async for event in voice.events():
        if event["type"] == "delegation":
            events.append(event)
        if len(events) == 2:
            break
    assert events == [{"type": "delegation", "id": "r1", "text": "Did the disk cleanup actually run?", "quick": True},
                      {"type": "delegation", "id": "d1", "text": "Run it.", "quick": False}]
    await voice.close()
