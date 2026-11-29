"""#61634: ``ultra`` is Hermes-internal and every wire clamps it; the display label used by the
effort pickers and ``/reasoning`` status must say what the route really sends."""
from agent.reasoning_effort import effort_display_label




def test_supported_level_label_is_the_level_itself():
    assert effort_display_label("max", "openai-codex", "gpt-5.6-sol") == "max"
    assert effort_display_label("high", None, None) == "high"
    assert effort_display_label("", None, None) == ""


def test_ultra_is_clamped_where_no_runtime_runs_it_verbatim():
    assert effort_display_label("ultra", "openai-codex", "gpt-5.6-sol").startswith("ultra (sends max")
    assert effort_display_label("ultra", "openai-codex", "gpt-5.6-sol", "codex_app_server").startswith(
        "ultra (sends max")  # no Codex runtime registered: its harness word is not on this route
