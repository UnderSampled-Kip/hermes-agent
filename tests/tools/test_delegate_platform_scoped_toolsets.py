"""A delegated child runs on platform ``subagent``: toolsets scoped to its parent's platform stay with the parent.

A Matrix chat's ``matrix_messages``/``matrix_calls`` post into and ring from the parent's room; a child that inherited
them saw "call the person in this Matrix DM" in its tool list. ``hermes_cli.toolset_scope`` already keeps them off
every other platform's configuration; the child's inherited and requested toolsets follow the same scope.
"""
from types import SimpleNamespace

from tools.delegate_tool_toolsets import _resolve_child_toolsets

MATRIX_ONLY = {"matrix_messages", "matrix_calls", "matrix_reactions"}


def _parent():
    return SimpleNamespace(enabled_toolsets=["terminal", "web", *sorted(MATRIX_ONLY), "plugin_agent_link"],
                           disabled_toolsets=None)


def test_an_inherited_matrix_toolset_stays_with_the_parent():
    enabled, disabled = _resolve_child_toolsets(_parent(), None, "leaf")
    assert not MATRIX_ONLY & set(enabled)
    assert {"terminal", "web", "plugin_agent_link"} <= set(enabled)
    assert MATRIX_ONLY <= set(disabled)  # also subtracted after any composite expansion


def test_a_requested_matrix_toolset_is_not_granted_either():
    enabled, disabled = _resolve_child_toolsets(_parent(), ["terminal", "matrix_calls", "matrix_messages"], "orchestrator")
    assert enabled == ["terminal", "delegation"]
    assert MATRIX_ONLY <= set(disabled)
