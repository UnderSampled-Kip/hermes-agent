"""Native runtime permission asks use Hermes' host approval APIs; absent capability fails closed (synthetic; no Matrix)."""
from types import SimpleNamespace

import pytest

from agent.transports import native_approval


def test_unattended_context_gets_no_callback(monkeypatch):
    monkeypatch.setattr("tools.approval_context._no_user_can_answer", lambda: True)
    assert native_approval.resolve_approval_callback() is None


def test_attended_cli_callback_is_reused(monkeypatch):
    sentinel = lambda *a, **k: "once"
    monkeypatch.setattr("tools.approval_context._no_user_can_answer", lambda: False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: sentinel)
    assert native_approval.resolve_approval_callback() is sentinel


def test_attended_gateway_uses_host_notifier_and_no_notifier_fails_closed(monkeypatch):
    monkeypatch.setattr("tools.approval_context._no_user_can_answer", lambda: False)
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None)
    monkeypatch.setattr("tools.approval_context._is_gateway_approval_context", lambda: True)
    monkeypatch.setattr("tools.approval._gateway_notify_cb", lambda key: object())
    assert native_approval.resolve_approval_callback() is native_approval.gateway_approval_prompt
    monkeypatch.setattr("tools.approval._gateway_notify_cb", lambda key: None)
    assert native_approval.resolve_approval_callback() is None


@pytest.mark.parametrize("decision,expected", [
    ({"resolved": True, "choice": "once"}, "once"), ({"resolved": True, "choice": "deny"}, "deny"),
    ({"resolved": False, "choice": None}, "timeout"), ({"cancelled": "interrupted"}, "unavailable"),
    ({"notify_failed": True}, "unavailable")])
def test_gateway_prompt_preserves_answer_deny_timeout_cancel(monkeypatch, decision, expected):
    seen = {}
    monkeypatch.setattr("tools.approval._gateway_notify_cb", lambda key: object())
    monkeypatch.setattr("tools.approval._await_gateway_decision",
                        lambda key, cb, data, surface="gateway": seen.update(data=data) or decision)
    assert native_approval.gateway_approval_prompt("cmd", "why") == expected
    assert seen["data"]["allow_permanent"] is False and seen["data"]["allow_session"] is False


@pytest.mark.parametrize("typed", ["session", "always"])
def test_gateway_prompt_clamps_a_typed_session_or_always_reply_to_once(monkeypatch, typed):
    monkeypatch.setattr("tools.approval._gateway_notify_cb", lambda key: object())
    monkeypatch.setattr("tools.approval._await_gateway_decision",
                        lambda key, cb, data, surface="gateway": {"resolved": True, "choice": typed})
    assert native_approval.gateway_approval_prompt("cmd", "why") == "once"
