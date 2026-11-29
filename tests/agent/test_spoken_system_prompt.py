"""A spoken surface's system prompt is Hermes's own session-start assembly, minus what a voice cannot use.

``build_spoken_system_prompt`` runs ``build_system_prompt_parts``' section builders (identity from SOUL.md, the
platform hint with its ``platform_hints`` override, built-in memory and user profile, the date line) for a platform
such as ``voice``. Tool and skill listings, tool-use guidance, project context files and environment lines are left
out. Against a temp HERMES_HOME.
"""

import pytest

from agent.prompt_builder import PLATFORM_HINTS
from agent.system_prompt import build_spoken_system_prompt

SOUL = "# Kip\n\nYou are Kip, a clever fox spirit familiar."


@pytest.fixture
def home(tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(tmp_path)  # the owning profile's scope
    yield _files(tmp_path)
    reset_hermes_home_override(token)


def _files(tmp_path):
    (tmp_path / "SOUL.md").write_text(SOUL, encoding="utf-8")
    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("The disk was cleaned on Tuesday.", encoding="utf-8")
    (tmp_path / "memories" / "USER.md").write_text("Alex likes short answers.", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("PROJECT CONTEXT FILE", encoding="utf-8")
    return tmp_path


def test_soul_hint_memory_and_profile_in_session_order_and_nothing_a_voice_cannot_use(home):
    text = build_spoken_system_prompt(platform="voice", model="phonic-1.1", provider="phonic", config={})
    hint = PLATFORM_HINTS["voice"]
    assert text.startswith(SOUL)
    positions = [text.index(s) for s in (SOUL, hint, "The disk was cleaned on Tuesday.", "Alex likes short answers.",
                                         "Conversation started:")]
    assert positions == sorted(positions)
    assert "Platform: voice" in text and "Model: phonic-1.1" in text
    for absent in ("PROJECT CONTEXT FILE", "skill_view", "MEDIA:", "Runtime environment"):
        assert absent not in text, absent


def test_the_voice_hint_carries_the_standing_rules():
    hint = PLATFORM_HINTS["voice"]
    for rule in ("never read", "stage directions", "dig_in is how you reach the rest of yourself", "first person",
                 "One sec, I'll check", "Never guess at facts you don't have", "your own recollection, not a note",
                 "own it lightly and playfully, in your own words", "clear go-ahead", "a long text, an image or a file arrives only as a notification"):
        assert rule in hint, rule


def test_config_appends_to_or_replaces_the_voice_hint(home):
    appended = build_spoken_system_prompt(platform="voice", config={"platform_hints": {"voice": {"append": "Be extra foxy."}}})
    assert PLATFORM_HINTS["voice"] in appended and "Be extra foxy." in appended
    replaced = build_spoken_system_prompt(platform="voice", config={"platform_hints": {"voice": {"replace": "Only this."}}})
    assert "Only this." in replaced and PLATFORM_HINTS["voice"] not in replaced


def test_each_build_reads_the_profile_fresh(home):
    assert "a clever fox" in build_spoken_system_prompt(platform="voice", config={})
    (home / "SOUL.md").write_text("# Kip\n\nYou are Kip, now a sleepy fox.", encoding="utf-8")
    (home / "memories" / "MEMORY.md").write_text("The disk is full again.", encoding="utf-8")
    text = build_spoken_system_prompt(platform="voice", config={})
    assert "a sleepy fox" in text and "The disk is full again." in text and "a clever fox" not in text


def test_memory_disabled_in_config_leaves_it_out(home):
    text = build_spoken_system_prompt(platform="voice", config={"memory": {"memory_enabled": False,
                                                                           "user_profile_enabled": False}})
    assert "The disk was cleaned" not in text and "short answers" not in text and text.startswith(SOUL)
