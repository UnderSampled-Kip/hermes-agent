"""``/voice-model``: the Matrix plugin's own command for the call voice (provider → model → voice), saved to config.yaml
the way /model saves its choice and read fresh at each call. Phonic is the default (newest model, the voice and speed
of Alex's Phonic ``kip`` agent). Upstream ``/voice`` is untouched."""

from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import voice_choice as V

PHONIC_VOICES = [{"id": "stella", "label": "Stella"}, {"id": "sabrina", "label": "Sabrina"}, {"id": "grant", "label": "Grant"}]
GPT_VOICES = [{"id": "account", "label": "the ChatGPT account's voice (now maple)"},
              {"id": "maple", "label": "Maple"}, {"id": "cove", "label": "Cove"}]


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_cli.config import atomic_config_write
    atomic_config_write(tmp_path / "config.yaml", {"platforms": {"matrix": {"extra": {"rtc": True}}}})
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    for name in ("MATRIX_RTC_VOICE_BACKEND", "MATRIX_RTC_VOICE_MODEL", "MATRIX_RTC_VOICE", "MATRIX_RTC_VOICE_SPEED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(V, "voices", lambda provider: {"phonic": PHONIC_VOICES, "gpt-live-direct": GPT_VOICES}.get(provider, []))
    return tmp_path


def _saved(home):
    from hermes_cli.config import read_user_config_raw
    return read_user_config_raw(home / "config.yaml")["platforms"]["matrix"]["extra"]


def test_the_default_is_phonic_with_the_kip_agents_voice_and_speed(home):
    assert V.settings() == {"provider": "phonic", "model": "phonic-1.1", "voice": "stella", "speed": 1.2}


def test_a_typed_choice_is_saved_and_the_next_call_reads_it_without_a_restart(home):
    reply = V.apply("phonic", "phonic-1", "sabrina", "1.1")
    assert "phonic phonic-1 (voice agent), voice sabrina, speed 1.1" in reply
    assert _saved(home) == {"rtc": True, "rtc_voice_backend": "phonic", "rtc_voice_model": "phonic-1", "rtc_voice": "sabrina",
                            "rtc_voice_speed": 1.1}
    assert V.settings() == {"provider": "phonic", "model": "phonic-1", "voice": "sabrina", "speed": 1.1}
    from plugins.platforms.matrix.rtc.service import MatrixRTCService, RTCConfig
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    backend = svc._voice_backend()  # the service reads the choice at call time
    assert (backend.model, backend.voice, backend.speed) == ("phonic-1", "sabrina", 1.1) and svc._voice_media() == "pcm"


def test_gpt_live_takes_a_per_session_voice_or_the_accounts(home):
    assert "voice maple" in V.apply("gpt-live-direct", "gpt-live-1.1-codex", "maple")
    assert _saved(home)["rtc_voice"] == "maple"
    from plugins.platforms.matrix.rtc.service import MatrixRTCService, RTCConfig
    backend = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))._voice_backend()
    assert backend.voice == "maple" and not hasattr(backend, "speed")
    assert "the ChatGPT account's voice" in V.apply("gpt-live-direct", "gpt-live-1.1-codex", "account")
    assert _saved(home)["rtc_voice"] == ""
    assert V.apply("gpt-live-direct", "gpt-live-1.1-codex", "maple", "1.2") == "`gpt-live-direct` has no speed setting."


def test_unknown_or_unavailable_choices_change_nothing(home):
    before = (home / "config.yaml").read_text()
    for args in (("talk",), ("codex-app-server",), ("phonic", "phonic-9"), ("phonic", "phonic-1.1", "nobody"),
                 ("phonic", "phonic-1.1", "stella", "3")):
        assert V.apply(*args).startswith(("Unknown", "`", "Speed"))
    assert (home / "config.yaml").read_text() == before


def test_the_pickers_ask_provider_model_voice(home):
    from hermes_cli.plugin_choices import bind_asker
    asked, answers = [], iter(["phonic", "phonic-1 (voice agent)", "Grant"])

    def asker(question, labels):
        asked.append((question, labels))
        return next(answers)
    with bind_asker(asker):
        reply = V.command("")
    assert [labels for _, labels in asked] == [["phonic", "gpt-live-direct", "codex-app-server (later)"],
                                               ["phonic-1.1 (voice agent)", "phonic-1 (voice agent)"],
                                               ["Stella", "Sabrina", "Grant"]]
    assert "voice grant" in reply and _saved(home)["rtc_voice"] == "grant"


def test_the_matrix_plugin_registers_voice_model_beside_an_untouched_voice():
    from hermes_cli.commands import resolve_command
    from plugins.platforms.matrix import adapter
    commands = {}
    ctx = SimpleNamespace(register_tool=lambda **kw: None, register_platform=lambda **kw: None,
                          register_command=lambda name, handler, **kw: commands.setdefault(name, (handler, kw)))
    adapter.register(ctx)
    assert commands["voice-model"][0] is V.command and resolve_command("voice-model") is None
    assert resolve_command("voice").name == "voice"  # the built-in, upstream's own


@pytest.mark.asyncio
async def test_a_matrix_style_chat_runs_the_hyphenated_command_and_answers_its_pickers(home, monkeypatch):
    from gateway.platforms.event import MessageEvent, MessageType
    from hermes_cli import plugins as plugins_mod
    from approval import clarify_gateway
    from tests.gateway.test_plugin_command_choice import _runner, _source, _TextAdapter
    from tests.waiting import async_wait_until
    assert MessageEvent(text="/voice-model phonic", message_type=MessageType.TEXT, source=_source()).get_command() == "voice-model"
    adapter = _TextAdapter()
    runner = _runner(adapter)
    adapter.set_message_handler(runner._handle_message)
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler", lambda name: V.command if name == "voice-model" else None)
    monkeypatch.setattr(clarify_gateway, "get_clarify_timeout", lambda: 20)

    def event(text):
        return MessageEvent(text=text, message_type=MessageType.TEXT, source=_source(), message_id=text)
    await adapter.handle_message(event("/voice-model"))
    for answer, cue in (("1", "Provider?"), ("2", "model?"), ("3", "voice?")):
        await async_wait_until(lambda: any(cue in s for s in adapter.sent), timeout=10)
        await adapter.handle_message(event(answer))
    await async_wait_until(lambda: any(s.startswith("Calls now use") for s in adapter.sent), timeout=10)
    assert _saved(home)["rtc_voice_model"] == "phonic-1" and _saved(home)["rtc_voice"] == "grant"


def test_the_cli_runs_the_hyphenated_plugin_command(home, monkeypatch):
    import cli as cli_mod
    from hermes_cli import gateway_plugin_commands, plugins as plugins_mod
    printed = []
    monkeypatch.setattr(gateway_plugin_commands, "run", lambda cli, name, args: None)  # no gateway here
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler", lambda name: V.command if name == "voice-model" else None)
    monkeypatch.setattr(cli_mod, "_cprint", lambda text: printed.append(text))
    fake = SimpleNamespace(session_id="s", _clarify_callback=lambda questions: {})
    cli_mod.HermesCLI._run_plugin_slash_command(fake, "/voice-model", "phonic phonic-1.1 sabrina")
    assert printed and "voice sabrina" in printed[0] and _saved(home)["rtc_voice"] == "sabrina"


def test_the_voice_is_kip_knows_what_it_can_do_and_responds_to_texts():
    from plugins.platforms.matrix.rtc.service import MatrixRTCService, RTCConfig
    text = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))._voice_instructions()
    assert text.startswith("You are Kip") and "never someone else" in text
    for able in ("hang up this call", "search the web", "send texts", "mark them read", "look at this machine",
                 "memory and past work"):
        assert able in text, able
    assert "Do not read it out or restate" in text
