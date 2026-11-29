"""``/voice-model``: the Matrix plugin's own command for the call voice, in ``/model``'s format
(``/voice-model [model|reset] [--provider name] [--voice name] [--speed x] [--global|--session] [--refresh]``):
this session's choice by default, ``--global`` saved to config.yaml, read fresh at each call. Model, voice and speed
are unified settings each provider maps onto its own fields; the rest passes through
(``rtc_voice_providers.<provider>.extra_session``), as model providers' ``extra_body`` does. The choices live in
config.yaml: unset means the provider's own default (only the model a session needs falls back to the provider's
first). Voice lists come from the providers' APIs through /model's catalog cache. Upstream ``/voice`` is untouched."""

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
    monkeypatch.setattr(V, "voices", lambda provider, refresh=False: {"phonic": PHONIC_VOICES,
                                                                       "gpt-live-direct": GPT_VOICES}.get(provider, []))
    return tmp_path


def _saved(home):
    from hermes_cli.config import read_user_config_raw
    return read_user_config_raw(home / "config.yaml")["platforms"]["matrix"]["extra"]


@pytest.fixture(autouse=True)
def _no_session_choices(monkeypatch):
    monkeypatch.setattr(V, "_session_choices", {})


def _service_backend(session_key=""):
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    call = Call(room_id="!r", controller="@s:x", direction="incoming")
    call.voice_choice = V.settings(session_key=session_key)  # what ``_voice_choice`` reads for the room at call start
    return svc._voice_backend(call), svc._voice_media(call)


def test_unset_settings_are_left_to_the_provider_and_config_sets_them(home):
    assert V.settings() == {"provider": "phonic", "model": "phonic-1.1", "voice": "", "speed": None,
                            "extra_session": None}
    backend, media = _service_backend()
    assert media == "pcm" and (backend.model, backend.voice, backend.speed, backend.extra_session) == (
        "phonic-1.1", "", None, {})
    from hermes_cli.config import atomic_config_write
    atomic_config_write(home / "config.yaml", {"platforms": {"matrix": {"extra": {  # Alex's choices, as config
        "rtc": True, "rtc_voice_backend": "phonic", "rtc_voice_model": "phonic-1.1", "rtc_voice": "stella",
        "rtc_voice_speed": 1.2, "rtc_voice_providers": {"phonic": {"extra_session": {
            "turn_taking": "relaxed", "min_words_to_interrupt": 2, "enable_assistant_backchannel": True,
            "assistant_backchannel_aggressiveness": 0.1}}}}}}})
    backend, _ = _service_backend()
    assert (backend.model, backend.voice, backend.speed) == ("phonic-1.1", "stella", 1.2)
    assert backend.extra_session == {"turn_taking": "relaxed", "min_words_to_interrupt": 2,
                                     "enable_assistant_backchannel": True, "assistant_backchannel_aggressiveness": 0.1}


def test_a_choice_is_this_sessions_by_default_and_global_saves_it(home):
    before = (home / "config.yaml").read_text()
    reply = V.command("phonic-1 --voice sabrina --speed 1.1", session_key="room-a")
    assert "phonic phonic-1 (voice agent), voice sabrina, speed 1.1" in reply and "--global" in reply
    assert (home / "config.yaml").read_text() == before  # session scope: nothing saved
    assert V.settings(session_key="room-a")["voice"] == "sabrina" and V.settings(session_key="room-b")["voice"] == ""
    backend, _ = _service_backend("room-a")
    assert (backend.model, backend.voice, backend.speed) == ("phonic-1", "sabrina", 1.1)
    assert "back to phonic phonic-1.1, voice the provider's default" in V.command("reset", session_key="room-a")
    assert "Saved to config" in V.command("phonic-1 --voice grant --speed 1.1 --global", session_key="room-a")
    assert _saved(home) == {"rtc": True, "rtc_voice_backend": "phonic", "rtc_voice_model": "phonic-1",
                            "rtc_voice": "grant", "rtc_voice_speed": 1.1}
    assert V.settings(session_key="room-b")["voice"] == "grant"  # every session's calls, from the next call


def test_the_command_uses_models_parser_and_its_errors(home):
    assert V.command("--provider gpt-live-direct --voice maple", session_key="s").startswith(
        "Calls now use gpt-live-direct gpt-live-1.1-codex")
    assert V.settings(session_key="s")["speed"] is None  # GPT-Live takes no speed
    for bad in ("phonic-1 --once", "phonic-1 --reasoning high", "reset --voice grant", "--voice", "phonic-1 --speed"):
        assert "Usage: /voice-model" in V.command(bad, session_key="s"), bad
    assert "has no model `phonic stella`" in V.command("phonic stella", session_key="s")  # the positional form is gone


def test_gpt_live_takes_a_per_session_voice_or_the_accounts(home):
    assert "voice maple" in V.apply("gpt-live-direct", "gpt-live-1.1-codex", "maple", persist=True)
    assert _saved(home)["rtc_voice"] == "maple"
    backend, media = _service_backend()
    assert media == "webrtc" and backend.voice == "maple" and backend.extra_session == {} and not hasattr(backend, "speed")
    assert "the ChatGPT account's voice" in V.apply("gpt-live-direct", "gpt-live-1.1-codex", "account", persist=True)
    assert _saved(home)["rtc_voice"] == ""
    assert V.apply("gpt-live-direct", "gpt-live-1.1-codex", "maple", "1.2") == "`gpt-live-direct` has no speed setting."


def test_unknown_or_unavailable_choices_change_nothing(home):
    before = (home / "config.yaml").read_text()
    for args in (("talk",), ("codex-app-server",), ("phonic", "phonic-9"), ("phonic", "phonic-1.1", "nobody"),
                 ("phonic", "phonic-1.1", "stella", "3")):
        assert V.apply(*args, persist=True).startswith(("Unknown", "`", "Speed"))
    assert (home / "config.yaml").read_text() == before and V._session_choices == {}


def test_extra_session_passes_through_as_configured(home):
    from hermes_cli.config import atomic_config_write
    atomic_config_write(home / "config.yaml", {"platforms": {"matrix": {"extra": {"rtc": True, "rtc_voice_providers": {
        "phonic": {"extra_session": {"min_words_to_interrupt": 4, "turn_taking": None, "vad_threshold": 0.6}}}}}}})
    backend, _ = _service_backend()
    assert backend.extra_session == {"min_words_to_interrupt": 4, "vad_threshold": 0.6}  # null: the provider's default


def test_extra_session_naming_a_field_we_own_is_refused_with_a_clear_error(home):
    from hermes_cli.config import atomic_config_write
    from plugins.platforms.matrix.rtc import voice_backend
    atomic_config_write(home / "config.yaml", {"platforms": {"matrix": {"extra": {"rtc": True, "rtc_voice_providers": {
        "phonic": {"extra_session": {"audio_speed": 1.4, "system_prompt": "x"}}}}}}})
    with pytest.raises(voice_backend.VoiceOptionsError, match="audio_speed, system_prompt, which Hermes owns"):
        _service_backend()
    reply = V.command("--speed 1.3", session_key="s")  # /voice-model says so too, and changes nothing
    assert "rtc_voice_providers.phonic.extra_session sets audio_speed" in reply and V._session_choices == {}
    with pytest.raises(voice_backend.VoiceOptionsError, match="must be a mapping"):
        voice_backend.extra_session("gpt-live-direct", ["audio"])
    with pytest.raises(voice_backend.VoiceOptionsError, match="audio"):
        voice_backend.extra_session("gpt-live-direct", {"audio": {"output": {"speed": 1.2}}})


def test_the_pickers_ask_provider_model_voice(home):
    from hermes_cli.plugin_choices import bind_asker
    asked, answers = [], iter(["phonic", "phonic-1 (voice agent)", "Grant"])

    def asker(question, labels):
        asked.append((question, labels))
        return next(answers)
    with bind_asker(asker):
        reply = V.command("", session_key="s")
    assert [labels for _, labels in asked] == [["phonic", "gpt-live-direct", "codex-app-server (later)"],
                                               ["phonic-1.1 (voice agent)", "phonic-1 (voice agent)"],
                                               ["Stella", "Sabrina", "Grant"]]
    assert "voice grant" in reply and V.settings(session_key="s")["voice"] == "grant"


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
    assert [(c["model"], c["voice"]) for c in V._session_choices.values()] == [("phonic-1", "grant")]
    assert "rtc_voice" not in _saved(home)  # the chat's session, not config


def test_the_cli_runs_the_hyphenated_plugin_command(home, monkeypatch):
    import cli as cli_mod
    from hermes_cli import gateway_plugin_commands, plugins as plugins_mod
    printed = []
    monkeypatch.setattr(gateway_plugin_commands, "run", lambda cli, name, args: None)  # no gateway here
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler", lambda name: V.command if name == "voice-model" else None)
    monkeypatch.setattr(cli_mod, "_cprint", lambda text: printed.append(text))
    fake = SimpleNamespace(session_id="s", _clarify_callback=lambda questions: {})
    cli_mod.HermesCLI._run_plugin_slash_command(fake, "/voice-model", "phonic-1.1 --voice sabrina --global")
    assert printed and "voice sabrina" in printed[0] and _saved(home)["rtc_voice"] == "sabrina"


def test_the_voices_instructions_are_hermess_assembly_for_the_voice_platform(tmp_path, monkeypatch):
    """No hand-written persona: SOUL, memory and the voice hint, built per call (``build_spoken_system_prompt``)."""
    from agent.prompt_builder import PLATFORM_HINTS
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    (tmp_path / "SOUL.md").write_text("You are Kip, a fox.", encoding="utf-8")
    svc = MatrixRTCService(SimpleNamespace(), RTCConfig(enabled=True))
    call = Call(room_id="!r", controller="@s:x", direction="incoming")
    call.voice_choice = {"provider": "phonic", "model": "phonic-1.1"}
    token = set_hermes_home_override(tmp_path)  # the room's profile scope, as ``_direct_open`` binds it
    try:
        text = svc._voice_instructions(call)
    finally:
        reset_hermes_home_override(token)
    assert text.startswith("You are Kip, a fox.") and PLATFORM_HINTS["voice"] in text and "Platform: voice" in text


def test_voice_lists_go_through_models_catalog_cache_with_refresh_and_offline_fallback(monkeypatch):
    """The provider's voice list is fetched once, served from /model's disk cache, re-fetched on --refresh, and kept
    when the provider cannot be reached."""
    from plugins.platforms.matrix.rtc import phonic
    real = V
    answers = [["stella", "sabrina"], ["stella", "sabrina", "grant"], []]
    fetched = []

    def fetch():
        fetched.append(1)
        return answers[len(fetched) - 1]
    monkeypatch.setattr(phonic, "voice_catalog", lambda: ("https://phonic.test/v1/voices", "key-a", fetch))
    assert [v["id"] for v in real.voices("phonic")] == ["stella", "sabrina"]
    assert [v["id"] for v in real.voices("phonic")] == ["stella", "sabrina"] and len(fetched) == 1  # cached
    assert [v["id"] for v in real.voices("phonic", refresh=True)] == ["stella", "sabrina", "grant"]
    assert [v["id"] for v in real.voices("phonic", refresh=True)] == ["stella", "sabrina", "grant"]  # offline: kept


def test_gpt_live_voices_start_with_the_accounts_and_fall_back_to_codexs_list(monkeypatch):
    from plugins.platforms.matrix.rtc import gpt_live_direct
    real = V
    monkeypatch.setattr(gpt_live_direct, "voice_catalog", lambda: ("https://chatgpt.test/voices", "tok", lambda: []))
    ids = [v["id"] for v in real.voices("gpt-live-direct")]
    assert ids[0] == "account" and ids[1:] == list(gpt_live_direct.V3_VOICES)
