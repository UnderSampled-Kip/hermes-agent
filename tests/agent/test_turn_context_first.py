"""A turn's host context (memory prefetch, pre_llm_call output such as usage_awareness's capacity snapshot, gateway
notes) comes before the user's own words, so the user's text ends the opening message.

Live 2026-11-26 10:56: the snapshot followed "Okay. Here's a test"; two follow-ups then joined the turn as
priority-now messages, which the CLI merged into one user message after that block. The snapshot sat between
Alex's messages and the second one's origin block read as the opener's. Same bytes for the Hermes loop
(``api_content``), Codex and Claude Code (``native_turn_input``).
"""
from datetime import datetime, timezone

from agent.turn_context import compose_user_api_content, native_turn_input

OPENER = "[Thu 2026-11-26 10:56:25 EST] Okay. Here's a test"
SNAPSHOT = "[Capacity snapshot, automatic.]\n- claude-code: Current session 73%"


def test_the_snapshot_comes_before_the_users_words_on_every_route():
    composed = compose_user_api_content(OPENER, "", SNAPSHOT)
    assert composed == f"{SNAPSHOT}\n\n{OPENER}" and composed.endswith(OPENER)
    native = native_turn_input([{"role": "user", "content": OPENER}], 0, OPENER, "", SNAPSHOT)
    assert native == composed, "the native runtimes submit the bytes the Hermes loop sends"
    assert compose_user_api_content(OPENER, "", "") is None and native_turn_input(
        [{"role": "user", "content": OPENER}], 0, OPENER, "", "") == OPENER


def test_memory_prefetch_and_plugin_context_keep_their_order_before_the_text():
    composed = compose_user_api_content(OPENER, "recalled fact", SNAPSHOT)
    assert composed.index("recalled fact") < composed.index(SNAPSHOT) < composed.index(OPENER)
    assert composed.endswith("\n\n" + OPENER)


def test_replay_keeps_the_sidecar_in_either_order():
    """A row written now (context first) and one written before (context after) both replay their exact bytes."""
    from gateway.run import _build_gateway_agent_history
    from gateway.message_timestamps import format_message_timestamp
    import hermes_time
    ts = datetime(2026, 11, 26, 15, 56, 25, tzinfo=timezone.utc).timestamp()
    stamped = f"{format_message_timestamp(ts, tz=hermes_time.get_timezone())} Okay. Here's a test"
    new, old = f"{SNAPSHOT}\n\n{stamped}", f"{stamped}\n\n{SNAPSHOT}"
    rows = [{"role": "user", "content": "Okay. Here's a test", "timestamp": ts, "api_content": new},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "Okay. Here's a test", "timestamp": ts, "api_content": old}]
    history, _ = _build_gateway_agent_history(rows, inject_timestamps=True)
    assert history[0].get("api_content") == new and history[2].get("api_content") == old
