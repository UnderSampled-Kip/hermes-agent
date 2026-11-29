"""matrix_messages: the model's one way to post a text in its own Matrix room (also mid-call, where answers are
spoken and never posted). The room and thread come from the session; the model can name neither."""

from types import SimpleNamespace

import json
import pytest

from gateway.platforms.base import SendResult

ROOM = "!call-room:example.org"
PEER = "@owner:example.org"


class _Adapter:
    def __init__(self, ok=True):
        self.ok, self.sent = ok, []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content, reply_to, metadata))
        return SendResult(success=True, message_id="$posted") if self.ok else SendResult(success=False, error="E2EE down")


@pytest.fixture
def adapter(monkeypatch):
    import tools.send_message_tool as smt
    live = _Adapter()

    async def on_loop(runner, make_coro, _msg):
        return await make_coro()

    monkeypatch.setattr(smt, "_live_adapter", lambda platform: (None, live))
    monkeypatch.setattr(smt, "_dispatch_on_gateway_loop", on_loop)
    return live


def _in_session(fn, **env):
    from gateway.session_context import clear_session_vars, set_session_vars
    tokens = set_session_vars(**{"platform": "matrix", "chat_id": ROOM, "user_id": PEER, **env})
    try:
        return fn()
    finally:
        clear_session_vars(tokens)


def test_send_posts_in_the_sessions_own_room_as_an_ordinary_message(adapter):
    from plugins.platforms.matrix import tools
    result = json.loads(_in_session(lambda: tools.matrix_messages({"action": "send", "text": "https://example.org/x"})))
    assert result == {"sent": True, "event_id": "$posted"}
    assert adapter.sent == [(ROOM, "https://example.org/x", None, None)]  # no reply relation: never a spoken answer


def test_send_stays_in_the_sessions_thread_and_ignores_any_named_room(adapter):
    from plugins.platforms.matrix import tools
    _in_session(lambda: tools.matrix_messages({"text": "hi", "room": "!elsewhere:example.org",
                                               "target": "matrix:!elsewhere:example.org"}), thread_id="$thread")
    assert adapter.sent == [(ROOM, "hi", None, {"thread_id": "$thread"})]


def test_send_reports_a_failed_post_and_never_claims_it_was_sent(monkeypatch):
    import tools.send_message_tool as smt
    from plugins.platforms.matrix import tools
    failing = _Adapter(ok=False)

    async def on_loop(runner, make_coro, _msg):
        return await make_coro()

    monkeypatch.setattr(smt, "_live_adapter", lambda platform: (None, failing))
    monkeypatch.setattr(smt, "_dispatch_on_gateway_loop", on_loop)
    out = _in_session(lambda: tools.matrix_messages({"text": "hi"}))
    assert "Not sent" in out and "E2EE down" in out and '"sent": true' not in out


def test_send_refuses_outside_matrix_empty_text_and_unknown_actions(adapter):
    from gateway.session_context import clear_session_vars, set_session_vars
    from plugins.platforms.matrix import tools
    tokens = set_session_vars(platform="telegram", chat_id="123", user_id="u")
    try:
        assert "only works in a Matrix conversation" in tools.matrix_messages({"text": "hi"})
    finally:
        clear_session_vars(tokens)
    assert "needs the text" in _in_session(lambda: tools.matrix_messages({"text": "  "}))
    assert "must be" in _in_session(lambda: tools.matrix_messages({"action": "broadcast", "text": "hi"}))
    assert adapter.sent == []


def test_the_schema_offers_no_destination():
    from plugins.platforms.matrix.tools import MATRIX_MESSAGES_SCHEMA
    assert set(MATRIX_MESSAGES_SCHEMA["parameters"]["properties"]) == {"action", "text", "ids"}


def test_it_registers_as_its_own_plugin_toolset_beside_reactions_and_calls():
    from plugins.platforms.matrix import tools
    registered = []
    tools.register_tools(SimpleNamespace(register_tool=lambda **kw: registered.append((kw["name"], kw["toolset"]))))
    assert ("matrix_messages", "matrix_messages") in registered
    assert {"matrix_react", "matrix_call"} <= {name for name, _ in registered}


def test_messages_and_calls_are_offered_on_matrix_only(monkeypatch):
    """Plugin toolsets default on wherever they are allowed, so without a scope rule these two reached every
    surface (and its tool_search catalog). A Matrix list that never names them still gets them."""
    import hermes_cli.tools_config as tools_config
    monkeypatch.setattr(tools_config, "_get_plugin_toolset_keys", lambda: {"matrix_messages", "matrix_calls"})
    matrix = {"platform_toolsets": {"matrix": ["terminal", "file", "matrix_reactions"]}}
    assert {"matrix_messages", "matrix_calls"} <= tools_config._get_platform_tools(matrix, "matrix")
    assert {"matrix_messages", "matrix_calls"} <= tools_config._get_platform_tools({}, "matrix")
    for platform in ("cli", "telegram", "cron", "api_server"):
        assert not {"matrix_messages", "matrix_calls"} & tools_config._get_platform_tools({}, platform), platform
    named = {"platform_toolsets": {"telegram": ["hermes-telegram", "matrix_messages", "matrix_calls"]}}
    assert not {"matrix_messages", "matrix_calls"} & tools_config._get_platform_tools(named, "telegram")
