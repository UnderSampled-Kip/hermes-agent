"""The call voice hangs up itself (Phonic's ``hang_up`` tool) once the caller is clearly done, after its goodbye.

Before: when Alex said goodbye, the voice had to dig in and Kip called ``matrix_call hangup``, leaving seconds of dead
air. Now the voice says goodbye and calls ``hang_up``; the gateway waits for the voice to stop and for the audio it
forwarded to play out at the caller, then ends the call the way ``matrix_call hangup`` does, so Kip still gets his
``call:ended`` turn. A caller who starts talking again cancels it. GPT-Live's V3 session has only client delegation (no
function tools, and a delegation carries the caller's words), so there the voice still digs in to hang up.

The live test of 2026-11-26 15:01-15:02 failed twice, and two tests below replay it:
  1. 15:02:02 the voice called hang_up with no goodbye; Alex's "Uh, goodbye" cancelled it; dead air.
  2. 15:02:18 the voice called it, said goodbye until 26.47; the call stayed up (a play-out clock fed by Phonic's idle
     silence frames never drained) until Alex's own "Bye." at 29.08 cancelled it.
"""
import asyncio
import base64
import time
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import phonic as P
from tests.gateway.test_matrix_rtc_phonic import _voice, _WS
from tests.waiting import async_wait_until

SILENT = base64.b64encode(bytes(960)).decode()  # Phonic's idle frame: 20 ms of digital silence


def _fast(monkeypatch):
    for name, value in (("HANGUP_SETTLE_S", 0.1), ("HANGUP_TAIL_S", 0.2), ("VOICE_TAIL_S", 0.1), ("HANGUP_MAX_S", 5.0),
                        ("GOODBYE_WAIT_S", 0.6), ("GOODBYE_CHECK_S", 0.3)):
        monkeypatch.setattr(P, name, value)


async def _open(monkeypatch):
    _fast(monkeypatch)
    ws = _WS([{"type": "ready_to_start_conversation"}])
    voice, _ = _voice(ws)
    await voice.open("Persona.")
    seen = []

    async def collect():
        async for event in voice.events():
            seen.append((time.monotonic(), event))
    task = asyncio.ensure_future(collect())
    return ws, voice, seen, task


def _spoken(text="Bye Alex!"):
    return {"type": "audio_chunk", "text": text, "audio": base64.b64encode(b"\5\0" * 480).decode()}


def _caller_says(ws, text):
    ws.feed({"type": "user_started_speaking"})
    ws.feed({"type": "input_text", "text": text})
    ws.feed({"type": "user_finished_speaking"})


def _idle_frames(ws, stop, rate=1.05):
    """Phonic's idle silence stream, a little faster than real time (as received), until ``stop`` is set."""
    async def run():
        while not stop.is_set():
            ws.feed({"type": "audio_chunk", "text": "", "audio": SILENT})
            await asyncio.sleep(0.02 / rate)
    return asyncio.ensure_future(run())


def _hangups(seen):
    return [at for at, event in seen if event["type"] == "hangup"]


def test_the_voice_has_a_hang_up_tool_for_when_the_caller_is_done():
    config = P.config_message(model="phonic-1.1", voice="", instructions="I", startup="", opening="none")
    names = [t.get("tool_schema", {}).get("function", {}).get("name") or t.get("name") for t in config["tools"]]
    assert names == ["dig_in", "remember", "hang_up", "choose_not_to_respond"]
    tool = config["tools"][2]
    function = tool["tool_schema"]["function"]
    assert (tool["type"], tool["execution_mode"], tool["wait_for_response"]) == ("custom_websocket", "async", False)
    assert function["strict"] is True and function["parameters"]["properties"] == {}
    # Phonic's timing flags: goodbye first, the tool once it has been said, and no reply after the tool (16:15:27).
    assert (tool["require_speech_before_tool_call"], tool["wait_for_speech_before_tool_call"],
            tool["forbid_speech_after_tool_call"]) == (True, True, True)
    for rule in ("clearly done", "goodbye", "Never on your own initiative", "never mid-conversation",
                 "Say your short goodbye out loud first"):
        assert rule in function["description"]
    assert "hang up" not in config["tools"][0]["tool_schema"]["function"]["description"]  # dig_in still can, unadvertised


def test_the_voice_hint_names_hang_up_and_keeps_dig_in_as_the_fallback():
    from agent.prompt_builder import PLATFORM_HINTS
    hint = PLATFORM_HINTS["voice"]
    assert "clearly done" in hint and "call hang_up" in hint and "Never hang up on your own initiative" in hint
    assert "If you have no hang_up tool, dig in at once to hang up." in hint  # GPT-Live, and the old path


@pytest.mark.asyncio
async def test_live_1_a_hang_up_without_a_goodbye_asks_for_one_and_the_callers_goodbye_does_not_cancel(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    stop = asyncio.Event()
    idle = _idle_frames(ws, stop)
    _caller_says(ws, "Yep. You should say goodbye too")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "80a1060f", "parameters": {}})
    await async_wait_until(lambda: [m for m in ws.of("generate_reply") if m.get("system_message")], timeout=5)
    assert ws.of("generate_reply")[-1] == {"type": "generate_reply", "system_message": P.GOODBYE_PROMPT}
    _caller_says(ws, "Uh, goodbye")  # 15:02:02.4-03.7: this cancelled it
    await asyncio.sleep(0.3)
    assert not _hangups(seen) and voice._hangup_at  # waiting for the goodbye it asked for, still on
    ws.feed({"type": "assistant_started_speaking"})
    ws.feed(_spoken("Bye Alex, talk soon!"))
    ws.feed({"type": "assistant_finished_speaking"})
    done = time.monotonic()
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert P.HANGUP_TAIL_S - 0.05 <= _hangups(seen)[0] - done <= P.HANGUP_TAIL_S + 0.5
    stop.set(); idle.cancel(); task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_live_2_the_call_ends_promptly_after_the_goodbye_despite_phonics_idle_frames(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    stop = asyncio.Event()
    idle = _idle_frames(ws, stop)
    await asyncio.sleep(0.5)  # call time before: the idle stream runs a little ahead of real time
    _caller_says(ws, "Hello?")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "6e90e3db", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})  # the voice speaks right away: no goodbye asked for
    for _ in range(10):
        ws.feed(_spoken("Still here, let me try again. Bye Alex!"))
        await asyncio.sleep(0.02)
    ws.feed({"type": "assistant_finished_speaking"})  # 15:02:26.470
    done = time.monotonic()
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert not [m for m in ws.of("generate_reply") if m.get("system_message")]
    assert _hangups(seen)[0] - done <= P.HANGUP_TAIL_S + 0.5  # not 2.6 s later, waiting on the idle frames
    stop.set(); idle.cancel(); task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_the_callers_own_bye_in_the_tail_does_not_cancel(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    monkeypatch.setattr(P, "HANGUP_TAIL_S", 0.6)
    _caller_says(ws, "Okay, that's all")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})
    ws.feed(_spoken())
    ws.feed({"type": "assistant_finished_speaking"})
    _caller_says(ws, "Bye.")  # 15:02:29: this cancelled it
    ws.feed({"type": "conversation_created", "conversation_id": "c"})  # any later event closes the utterance
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["oh wait, one more thing", "Actually could you check the disk space first",
                                   "Hold on", "Can you send me that link before you go"])
async def test_substantive_new_speech_cancels(monkeypatch, words):
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Thanks, bye")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})
    await asyncio.sleep(0.05)
    _caller_says(ws, words)
    ws.feed({"type": "assistant_finished_speaking"})
    await asyncio.sleep(0.8)
    assert not _hangups(seen) and not voice._hangup_at
    task.cancel()
    await voice.close()


@pytest.mark.parametrize(("words", "cancels"), [
    ("Uh, goodbye", False), ("Bye.", False), ("Mm?", False), ("Hello?", False), ("Okay, thanks Kip, talk to you later",
     False), ("Yeah bye bye, have a nice evening", False), ("oh wait", True), ("not yet", True),
    ("Actually one more question", True), ("Could you also book the table for tomorrow", True)])
def test_the_cancel_rule(words, cancels):
    assert P._cancels_hangup(words) is cancels


@pytest.mark.asyncio
async def test_a_goodbye_that_never_comes_still_hangs_up(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Bye")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    started = time.monotonic()
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert _hangups(seen)[0] - started >= P.GOODBYE_CHECK_S + P.GOODBYE_WAIT_S - 0.05
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_a_voice_that_never_stops_is_hung_up_at_the_cap(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    monkeypatch.setattr(P, "HANGUP_MAX_S", 0.5)
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h1", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})  # and never finishes
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_the_hang_up_tools_own_timeout_is_not_a_delegation_error(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    voice._hangup_ids.add("h1")
    ws.feed({"type": "tool_call_output_processed", "tool_call_id": "h1", "timed_out": True})
    ws.feed({"type": "tool_call_output_processed", "tool_call_id": "d1", "timed_out": True})
    await async_wait_until(lambda: [e for _, e in seen if e["type"] == "error"], timeout=5)
    await asyncio.sleep(0.1)
    assert [e["message"] for _, e in seen if e["type"] == "error"] == ["delegation timed out at Phonic's tool timeout"]
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_the_service_ends_the_call_as_a_hangup_and_kip_gets_his_call_end_turn():
    """The gateway side: the voice's ``hangup`` event is ``hangup()`` by Kip's own account (no control check, auto-join
    suppressed for the memberships present), whose ``_end`` wakes Kip with the call-end turn as any hang-up does."""
    from plugins.platforms.matrix.rtc.service import VOICE_HANGUP_REASON, Call, MatrixRTCService, RTCConfig
    ended, wakes = [], []

    class Voice:
        MEDIA = "pcm"

        def __init__(self):
            self.q = asyncio.Queue()

        async def events(self):
            while True:
                yield await self.q.get()

        async def close(self):
            pass

    kip = SimpleNamespace(mxid="@kip:x", device_id="KIPDEV")
    svc = MatrixRTCService(SimpleNamespace(_client=kip), RTCConfig(enabled=True))
    svc._remote_members = lambda room_id: []
    call = svc.calls["!r"] = Call(room_id="!r", controller="@s:x", direction="incoming", state="active", voice="on")
    call.direct = voice = Voice()
    real_end = svc._end

    async def end(c, reason):
        ended.append(reason)
        c.connected = True

        async def release(c):
            pass
        svc._release = release
        svc.host = SimpleNamespace(_client=kip,
                                   _rtc_call_ended=lambda room, call_id, why: asyncio.sleep(0, wakes.append((room, why))))
        await real_end(c, reason)
    svc._end = end
    task = asyncio.ensure_future(svc._direct_events(call, voice))
    voice.q.put_nowait({"type": "hangup"})
    await async_wait_until(lambda: wakes, timeout=5)
    assert ended == [VOICE_HANGUP_REASON] and call.state == "ended" and call.ended_reason == VOICE_HANGUP_REASON
    assert wakes == [("!r", VOICE_HANGUP_REASON)]  # Kip's call:ended turn
    await asyncio.sleep(0.05)
    assert task.done()


@pytest.mark.asyncio
async def test_live_16_15_a_goodbye_already_under_way_is_never_prompted_for_again(monkeypatch):
    """16:15:27.478 the caller finished; .502 tool_call hang_up; .577 the voice started (its goodbye). The double goodbye
    that followed was Phonic's own reply after the tool (now ``forbid_speech_after_tool_call``): the gateway must not
    add one, and hangs up promptly once the voice has finished."""
    ws, voice, seen, task = await _open(monkeypatch)
    stop = asyncio.Event()
    idle = _idle_frames(ws, stop)
    _caller_says(ws, "Okay, goodnight Kip")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "cdb07368", "parameters": {}})
    await asyncio.sleep(0.075)
    ws.feed({"type": "assistant_started_speaking"})
    for _ in range(15):
        ws.feed(_spoken("Alright then, goodbye Alex, sleep well and enjoy your turkey coma"))
        await asyncio.sleep(0.03)
    ws.feed({"type": "assistant_finished_speaking"})
    done = time.monotonic()
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert not [m for m in ws.of("generate_reply") if m.get("system_message")]  # never asked for a second goodbye
    assert _hangups(seen)[0] - done <= P.HANGUP_TAIL_S + 0.5
    stop.set(); idle.cancel(); task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_voice_audio_after_the_request_counts_as_its_goodbye_even_without_a_turn_event(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Bye")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    for _ in range(8):  # Phonic's speaking event late or missing: its audio is the evidence
        ws.feed(_spoken("Bye Alex!"))
        await asyncio.sleep(0.03)
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert not [m for m in ws.of("generate_reply") if m.get("system_message")]
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_with_phonics_speech_first_dispatch_the_tool_arrives_after_the_goodbye_and_ends_promptly(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Goodnight")
    ws.feed({"type": "assistant_started_speaking"})
    ws.feed(_spoken("Goodnight Alex!"))
    ws.feed({"type": "assistant_finished_speaking"})
    await asyncio.sleep(0.3)  # the voice's audio has gone quiet
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    called = time.monotonic()
    await async_wait_until(lambda: _hangups(seen), timeout=5)
    assert not [m for m in ws.of("generate_reply") if m.get("system_message")]
    assert _hangups(seen)[0] - called <= P.HANGUP_SETTLE_S + 0.3
    task.cancel()
    await voice.close()


def test_no_emoji_reach_the_voice(tmp_path, monkeypatch):
    """16:15: '🦊' was in the voice's spoken text; SOUL.md signs off with it. The voice's instructions and Kip's brief
    are emoji-free, and the hint says so."""
    from agent.prompt_builder import PLATFORM_HINTS
    from agent.system_prompt import build_spoken_system_prompt
    from plugins.platforms.matrix.rtc.voice_backend import startup_text
    home = tmp_path / "home"
    home.mkdir()
    (home / "SOUL.md").write_text("You are Kip 🦊, warm and direct. Sign off with 🦊 ✨.\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    prompt = build_spoken_system_prompt(platform="voice", config={})
    assert "You are Kip" in prompt and "🦊" not in prompt and "✨" not in prompt
    assert startup_text("Turkey day 🦃 with family.", "Happy Thanksgiving! 🦊") == (
        "Turkey day  with family.\n\nsuggested opening: Happy Thanksgiving!")
    assert "not even one your written style uses" in PLATFORM_HINTS["voice"]


@pytest.mark.asyncio
async def test_live_16_28_three_goodbyes_in_one_stretch_are_cut_at_the_goodbye_limit(monkeypatch):
    """16:27:58.958 the caller finished ("Cheers."); .978 tool_call hang_up 9127e979; 59.043-08.937 the voice spoke one
    8.9 s stretch: "Cheers, talk soon ... I'm still here if you need anything else ..." and more (Phonic's async tool
    is fire-and-forget, the conversation goes on). Now the voice's Phonic flags forbid that; and if they don't, a
    goodbye still going GOODBYE_MAX_S after the request ends there, not when the voice runs out."""
    monkeypatch.setattr(P, "GOODBYE_MAX_S", 1.0)
    ws, voice, seen, task = await _open(monkeypatch)
    stop = asyncio.Event()
    idle = _idle_frames(ws, stop)
    _caller_says(ws, "Cheers.")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "9127e979", "parameters": {}})
    await asyncio.sleep(0.065)
    ws.feed({"type": "assistant_started_speaking"})
    started = time.monotonic()
    for _ in range(100):  # 3 s of goodbyes, far past the limit
        if _hangups(seen):
            break
        ws.feed(_spoken("Cheers, talk soon. I'm still here if you need anything else."))
        await asyncio.sleep(0.03)
    assert _hangups(seen) and _hangups(seen)[0] - started <= 1.0 + 0.3
    stop.set(); idle.cancel(); task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_a_second_turn_after_the_goodbye_does_not_hold_the_line(monkeypatch):
    """If Phonic still replies after the tool (a new turn after the goodbye finished), the call ends HANGUP_TAIL_S after
    the goodbye, not after the chatter."""
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Okay, bye")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})
    for _ in range(5):
        ws.feed(_spoken("Bye Alex!"))
        await asyncio.sleep(0.03)
    ws.feed({"type": "assistant_finished_speaking"})
    said = time.monotonic()
    await asyncio.sleep(0.05)
    ws.feed({"type": "assistant_started_speaking"})  # the second goodbye
    for _ in range(40):
        if _hangups(seen):
            break
        ws.feed(_spoken("Enjoy the rest of your Thanksgiving!"))
        await asyncio.sleep(0.03)
    assert _hangups(seen) and _hangups(seen)[0] - said <= P.HANGUP_TAIL_S + 0.3
    task.cancel()
    await voice.close()


@pytest.mark.asyncio
async def test_a_caller_who_keeps_talking_after_the_goodbye_still_cancels(monkeypatch):
    ws, voice, seen, task = await _open(monkeypatch)
    _caller_says(ws, "Bye")
    ws.feed({"type": "tool_call", "tool_name": "hang_up", "tool_call_id": "h", "parameters": {}})
    ws.feed({"type": "assistant_started_speaking"})
    ws.feed(_spoken("Bye!"))
    ws.feed({"type": "assistant_finished_speaking"})
    ws.feed({"type": "user_started_speaking"})
    ws.feed({"type": "input_text", "text": "oh wait, one more thing"})
    await asyncio.sleep(0.05)
    ws.feed({"type": "user_finished_speaking"})
    ws.feed({"type": "assistant_started_speaking"})  # its reply closes the utterance, which cancels the hang-up
    ws.feed(_spoken("Sure, what is it?"))
    await asyncio.sleep(0.6)
    assert not _hangups(seen) and not voice._hangup_at
    task.cancel()
    await voice.close()
