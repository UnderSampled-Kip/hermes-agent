"""A delegated child's native-runtime ask reaches the gateway human instead of the subagent deny placeholder.

The Codex exec-wire half lives with the codex-runtime plugin tests.
"""
import pytest

from agent.transports import native_approval


# A delegate_task child runs on a worker whose thread-local approval slot holds the subagent placeholder
# (deny by default). In a gateway turn that placeholder must not shadow the originating session's notifier:
# the ask has to reach the human, whose answer (approve OR deny) is what the child gets.
@pytest.fixture
def gateway_child(monkeypatch):
    from approval import context as approval_context, gate as approval
    from tools import terminal_tool
    from agent.subagents.config import _get_subagent_approval_callback
    key, delivered = "matrix:child-approval-test", []
    token = approval_context.set_current_session_key(key)
    monkeypatch.setattr(approval_context, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr(approval_context, "_is_gateway_approval_context", lambda: True)
    terminal_tool.set_approval_callback(_get_subagent_approval_callback())
    try:
        yield key, delivered
    finally:
        terminal_tool.set_approval_callback(None)
        approval.unregister_gateway_notify(key)
        approval_context.reset_current_session_key(token)


@pytest.mark.parametrize("answer,expected", [("once", "once"), ("deny", "deny")])
def test_delegated_child_ask_reaches_gateway_human_and_keeps_their_answer(gateway_child, answer, expected):
    from approval import gate as approval
    key, delivered = gateway_child
    approval.register_gateway_notify(key, lambda data: (delivered.append(data), approval.resolve_gateway_approval(key, answer)))
    callback = native_approval.resolve_approval_callback()
    assert callback("run escalated", "needs network", allow_permanent=False) == expected
    assert len(delivered) == 1 and delivered[0]["allow_session"] is False


def test_delegated_child_without_gateway_notifier_stays_denied(gateway_child):
    callback = native_approval.resolve_approval_callback()
    assert callback("run escalated", "needs network", allow_permanent=False) == "deny"


def test_delegated_child_explicit_auto_approve_opt_in_is_still_honored(gateway_child, monkeypatch):
    from approval import gate as approval
    from tools import terminal_tool
    from agent.subagents.config import _subagent_auto_approve
    key, delivered = gateway_child
    approval.register_gateway_notify(key, delivered.append)
    terminal_tool.set_approval_callback(_subagent_auto_approve)
    assert native_approval.resolve_approval_callback() is _subagent_auto_approve
    assert delivered == []
