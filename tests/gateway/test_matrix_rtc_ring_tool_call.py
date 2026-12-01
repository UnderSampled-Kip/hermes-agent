"""The ring notice's ``tool_call`` is the bridge's real shape, so a thread that reaches ``matrix_call`` only through
Tool Search answers without ``tool_describe`` first (2026-12-01 calls #4/#5 spent 5.5 s and 8.1 s of the ring there).

Schema proof only, through the real bridge parse, scope check, schema validation and registry dispatch (the
``matrix_call`` handler is a recorder; nothing reaches a gateway). Whether the ring is now answered faster is a live
measurement, not something this proves.
"""
import json
import re

import pytest

from plugins.platforms.matrix.rtc.call_room import ring_notice
from plugins.platforms.matrix.tools import MATRIX_CALL_SCHEMA


def _notice_call(**brief):
    raw = re.search(r'`(\{"calls".*?\]\})`', ring_notice("Ada")).group(1)
    args = json.loads(raw)
    args["calls"][0]["arguments"].update(brief)
    return args


@pytest.fixture
def recorded():
    from tools.registry import registry
    calls = []

    def handler(args, **_kw):
        calls.append(args)
        return json.dumps({"ok": True})

    registry.register(name="matrix_call", toolset="matrix_calls", schema=MATRIX_CALL_SCHEMA, handler=handler,
                      check_fn=lambda: True, override=True)
    try:
        yield calls
    finally:
        registry.deregister("matrix_call")


def test_the_notice_names_the_answer_in_the_matrix_call_schema():
    (entry,) = _notice_call()["calls"]
    props = MATRIX_CALL_SCHEMA["parameters"]["properties"]
    assert entry["name"] == "matrix_call" and set(entry["arguments"]) <= set(props)
    assert entry["arguments"]["action"] == "answer" and "answer" in props["action"]["enum"]


def test_the_bridge_dispatches_the_notice_call_to_matrix_call(recorded):
    from model_tools import handle_function_call
    brief = {"memory": "We were tidying the test list.", "opening": "Hi, I'm here."}

    out = handle_function_call("tool_call", _notice_call(**brief), task_id="t", enabled_toolsets=["matrix_calls"])

    assert json.loads(out) == {"ok": True}
    assert recorded == [{"action": "answer", **brief}]


def test_a_codex_thread_that_lists_matrix_call_is_sent_to_it_directly():
    """The notice's condition: Codex refuses a ``tool_call`` for a tool its thread lists itself (call it directly)."""
    from agent.transports.dynamic_tools import _listed_directly
    args = _notice_call()
    assert _listed_directly({"hermes_tool_call": "tool_call"}, "tool_call", args) is None
    assert _listed_directly({"hermes_tool_call": "tool_call", "hermes_matrix_call": "matrix_call"},
                            "tool_call", args) == "hermes_matrix_call"
