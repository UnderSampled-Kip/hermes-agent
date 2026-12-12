"""A runtime chosen explicitly for a session (``/model --runtime``) is saved with the session's provider/model/base_url,
survives a restart and keeps its top precedence slot; a session with no explicit runtime keeps re-resolving from config.
Synthetic runtimes/credentials; the store is the real SessionStore."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent import agent_runtime as nr
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore, sanitize_model_override
from gateway.slash_commands_model import _ModelSwitchContext
from hermes_cli import model_switch, runtime_provider


class _Native(nr.AgentRuntime):
    def __init__(self, name, spellings=()):
        self.name = self.api_mode = name
        self.spellings, self.forward_api_modes, self.forward_credentials = spellings, ("chat_completions",), ("api_key",)

    def eligible(self, provider, requested_provider=""):
        return False


def _source():
    return SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", user_name="t", chat_type="dm")


@pytest.fixture
def store_factory(tmp_path, monkeypatch):
    import hermes_state

    def _raise():
        raise RuntimeError("SQLite disabled in test")
    monkeypatch.setattr(hermes_state, "SessionDB", _raise)
    return lambda: SessionStore(sessions_dir=tmp_path, config=GatewayConfig())


def _runner(store):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._session_model_overrides, runner._pending_model_notes = {}, {}
    runner._pending_one_turn_model_restores, runner._session_db = {}, None
    runner._evict_cached_agent = lambda key: None
    runner._channel_override_for = lambda source: None
    return runner


@pytest.fixture(autouse=True)
def synthetic(monkeypatch):
    monkeypatch.setitem(nr._REGISTRY, "claude_code", _Native("claude_code", ("claude-code",)))
    monkeypatch.setitem(nr._REGISTRY, "codex_app_server", _Native("codex_app_server", ("codex",)))
    cfg = {"runtime": {"provider_defaults": {"anthropic": "claude_code"}}}
    monkeypatch.setattr(runtime_provider, "load_config", lambda: cfg)
    monkeypatch.setattr(runtime_provider, "_ladder_rungs", lambda requested, key, url, model: [{
        "provider": requested, "api_mode": "chat_completions", "api_key": key or "synthetic-key",
        "base_url": url or "https://synthetic.invalid/v1", "source": "test"}])
    monkeypatch.setattr(model_switch, "_validate_switch", lambda st: None)
    monkeypatch.setattr("gateway.session_setting_commands.local_authority_live", lambda runner, source: (None, None))
    monkeypatch.setattr("gateway.slash_commands_model._model_switch_skew_guard", lambda: None)
    return cfg


def _switch(runner, key, model, provider="", runtime="", *, persist_global=False, current_provider="openrouter"):
    ctx = _ModelSwitchContext(session_key=key, source=_source(), config_path=None, persist_global=persist_global,
                              current_model="m", current_provider=current_provider)
    ctx.apply_override(runner._session_model_overrides.get(key, {}))
    result, error = asyncio.run(runner._perform_model_switch(ctx, model, provider, _source(), runtime))
    if result is not None:
        asyncio.run(runner._record_model_switch(result, ctx, source=_source(), one_turn=False, picker=False))
    return result, error


def _rehydrate(store, key, monkeypatch, calls):
    def fake(provider, target_model=None, **kw):
        calls.append((provider, kw))
        mode = kw.get("runtime_selection") or "chat_completions"
        return {"api_key": "fresh", "api_mode": mode, "base_url": "https://synthetic.invalid/v1", "provider": provider}
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", fake)
    runner = _runner(store)
    runner._rehydrate_session_model_override(key)
    return runner._session_model_overrides[key]


def test_runtime_flag_saves_the_runtime_and_survives_a_restart(store_factory, monkeypatch):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    result, error = _switch(runner, key, "claude-sonnet-5-5", "openrouter", "claude-code")  # a spelling
    assert error is None and result.runtime == "claude_code"  # stored canonically
    saved = runner._session_model_overrides[key]
    assert (saved["provider"], saved["runtime"], saved["api_mode"]) == ("openrouter", "claude_code", "claude_code")

    persisted = store_factory().get_model_override(key)   # restart: sessions.json holds it, minus every secret
    assert persisted["runtime"] == "claude_code" and "api_key" not in persisted and "api_mode" not in persisted
    assert "synthetic-key" not in json.dumps(persisted)
    calls = []
    override = _rehydrate(store_factory(), key, monkeypatch, calls)
    assert calls == [("openrouter", {"runtime_selection": "claude_code"})]
    assert (override["runtime"], override["api_mode"]) == ("claude_code", "claude_code")


def test_runtime_alone_keeps_the_model_and_provider(store_factory):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    result, error = _switch(runner, key, "m", "", "codex", current_provider="openai")
    assert error is None and (result.new_model, result.target_provider, result.runtime) == ("m", "openai", "codex_app_server")


def test_explicit_runtime_outranks_a_changed_profile_mapping_after_restart(store_factory, synthetic):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    _switch(_runner(store), key, "claude-sonnet-5-5", "anthropic", "codex")
    synthetic["runtime"] = {"agent": "default", "provider_defaults": {"anthropic": "default"}}
    runner = _runner(store_factory())
    runner._rehydrate_session_model_override(key)
    assert runner._session_model_overrides[key]["api_mode"] == "codex_app_server"


def test_session_without_an_explicit_runtime_keeps_following_config(store_factory, synthetic):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    _switch(_runner(store), key, "claude-sonnet-5-5", "anthropic")  # a plain provider switch
    persisted = store_factory().get_model_override(key)
    assert "runtime" not in persisted
    runner = _runner(store_factory())
    runner._rehydrate_session_model_override(key)
    assert "runtime" not in runner._session_model_overrides[key]
    assert runner._session_model_overrides[key]["api_mode"] == "claude_code"  # profile provider_defaults, as today
    synthetic["runtime"] = {"provider_defaults": {"anthropic": "default"}}      # a mapping change still reaches it
    runner = _runner(store_factory())
    runner._rehydrate_session_model_override(key)
    assert runner._session_model_overrides[key]["api_mode"] == "chat_completions"


def test_switch_to_another_provider_keeps_a_runtime_it_can_run_and_otherwise_lands_without_it(store_factory, monkeypatch):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    _switch(runner, key, "claude-sonnet-5-5", "anthropic", "codex")
    assert store.get_model_override(key)["runtime"] == "codex_app_server"
    result, error = _switch(runner, key, "glm-x", "zai", current_provider="anthropic")   # the picker's shape
    assert error is None and result.runtime == "codex_app_server"
    assert store_factory().get_model_override(key)["runtime"] == "codex_app_server"
    monkeypatch.setattr(nr._REGISTRY["codex_app_server"], "forward_api_modes", ("codex_responses",))
    result, error = _switch(runner, key, "gpt-x", "deepseek", current_provider="zai")
    assert error is None and result.runtime == "" and result.target_provider == "deepseek"
    assert "runtime codex_app_server was not kept for provider deepseek" in result.warning_message
    assert "runtime" not in runner._session_model_overrides[key]
    assert "runtime" not in store_factory().get_model_override(key)


def test_model_only_switch_keeps_the_runtime_while_the_provider_holds(store_factory):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    _switch(runner, key, "claude-sonnet-5-5", "anthropic", "codex")
    result, error = _switch(runner, key, "claude-opus-5-5", current_provider="anthropic")
    assert error is None and (result.new_model, result.runtime) == ("claude-opus-5-5", "codex_app_server")
    assert store_factory().get_model_override(key)["runtime"] == "codex_app_server"


def test_model_only_switch_that_leaves_the_provider_clears_it_instead_of_failing(store_factory, monkeypatch):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    _switch(runner, key, "claude-sonnet-5-5", "anthropic", "codex")
    real = model_switch._switch_model_once

    def once(raw, current_provider, current_model, cb, ck, g, explicit, up, cp, runtime):
        if runtime:  # the saved runtime cannot serve the provider this model lives on
            return model_switch.ModelSwitchResult(success=False, error_message="refusing to fall back")
        return real(raw, "deepseek", current_model, cb, ck, g, explicit, up, cp, runtime)
    monkeypatch.setattr(model_switch, "_switch_model_once", once)
    result, error = _switch(runner, key, "gpt-x", current_provider="anthropic")
    assert error is None and result.target_provider == "deepseek" and result.runtime == ""
    assert "runtime" not in store_factory().get_model_override(key)


def test_failed_switch_with_the_runtime_still_reports_the_original_error(store_factory, monkeypatch):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    _switch(runner, key, "claude-sonnet-5-5", "anthropic", "codex")
    monkeypatch.setattr(model_switch, "_switch_model_once", lambda *a: model_switch.ModelSwitchResult(
        success=False, error_message="runtime plugin missing", target_provider="anthropic"))
    result, error = _switch(runner, key, "claude-opus-5-5", current_provider="anthropic")
    assert result is None and "runtime plugin missing" in error
    assert runner._session_model_overrides[key]["runtime"] == "codex_app_server"  # untouched


def test_runtime_with_config_persistence_or_in_a_local_session_is_refused_not_dropped(store_factory, monkeypatch):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    result, error = _switch(_runner(store), key, "m", "anthropic", "codex", persist_global=True)
    assert result is None and "--session" in error and store.get_model_override(key) is None
    monkeypatch.setattr("gateway.session_setting_commands.local_authority_live",
                        lambda runner, source: (SimpleNamespace(), SimpleNamespace()))
    result, error = _switch(_runner(store), key, "m", "anthropic", "codex")
    assert result is None and "launch policy" in error


def test_an_unknown_or_unservable_runtime_is_refused_before_anything_is_saved(store_factory):
    store = store_factory()
    key = store.get_or_create_session(_source()).session_key
    runner = _runner(store)
    result, error = _switch(runner, key, "m", "anthropic", "no-such-runtime")
    assert result is None and "unknown runtime" in error and store.get_model_override(key) is None


def test_the_override_a_session_stores_never_holds_a_secret_or_a_wire_mode():
    cleaned = sanitize_model_override({"model": "m", "provider": "openai", "base_url": "https://x/v1", "runtime": "codex_app_server",
                                       "api_key": "sk-secret", "api_mode": "codex_app_server", "request_overrides": {"a": 1}})
    assert cleaned == {"model": "m", "provider": "openai", "base_url": "https://x/v1", "runtime": "codex_app_server"}
    assert sanitize_model_override({"model": "m", "runtime": ""}) == {"model": "m"}


def test_legacy_sessions_without_a_runtime_field_load_unchanged():
    legacy = {
        "session_key": "k", "session_id": "s", "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        "platform": "telegram", "chat_type": "dm",
        "model_override": {"model": "gpt-5o", "provider": "openai", "base_url": "https://api.openai.example/v1"},
    }
    entry = SessionEntry.from_dict(json.loads(json.dumps(legacy)))
    assert entry.model_override == legacy["model_override"]
    assert entry.to_dict()["model_override"] == legacy["model_override"]  # nothing invented on write-back


def test_the_confirmation_and_status_lines_name_the_explicit_runtime():
    from agent.i18n import t
    assert "codex_app_server" in t("gateway.model.runtime_label", runtime="codex_app_server")
    assert "codex_app_server" in t("gateway.status.runtime", runtime="codex_app_server")
