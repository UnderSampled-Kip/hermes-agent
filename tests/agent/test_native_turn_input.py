"""``native_turn_input``: the user input a native runtime submits for the current turn.

The Hermes loop sends ``build_api_messages``' view of the turn (user content + ephemeral context); a native
runtime sends the same bytes, once, without an ``api_content`` sidecar. Whole-turn delivery through the real
Codex and Claude transports is covered in ``tests/e2e/core/providers/test_runtime_selection_e2e.py``."""

from agent.turn_context import compose_user_api_content, native_turn_input

PREFETCH = "user prefers dark mode"
PLUGIN = "capacity: week 8% fresh"


def test_string_turn_gets_prefetch_and_plugin_context_exactly_as_the_hermes_loop_composes_it():
    messages = [{"role": "assistant", "content": "earlier"}, {"role": "user", "content": "question"}]
    sent = native_turn_input(messages, 1, "question", PREFETCH, PLUGIN)
    assert sent == compose_user_api_content("question", PREFETCH, PLUGIN)
    assert sent.endswith("\n\nquestion") and PREFETCH in sent and PLUGIN in sent  # the user's words end the message
    assert messages[1]["content"] == "question"          # the transcript row is untouched


def test_turn_without_ephemeral_context_is_sent_unchanged():
    assert native_turn_input([{"role": "user", "content": "question"}], 0, "question", "", "") == "question"


def test_list_content_is_sent_as_the_live_parts_that_already_carry_the_context():
    parts = [{"type": "text", "text": "what is this"}, {"type": "text", "text": PLUGIN}]
    assert native_turn_input([{"role": "user", "content": parts}], 0, parts, "", PLUGIN) is parts


def test_a_turn_row_that_is_not_the_current_user_message_falls_back_to_the_submitted_text():
    assert native_turn_input([], 0, "question", "", PLUGIN) == f"{PLUGIN}\n\nquestion"
    assert native_turn_input([{"role": "assistant", "content": "x"}], 0, "question", "", PLUGIN) == f"{PLUGIN}\n\nquestion"
