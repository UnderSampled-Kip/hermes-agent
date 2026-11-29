"""A native session binding (Claude session / Codex thread) is stamped with the newest Hermes transcript row it has
seen. Real SessionDB; the cursor must follow the persisted rows, not a message count, so compaction, rewind and
another runtime's turns all read as stale while the turn being submitted never does."""

import pytest

from agent.runtime_history_seed import binding_is_stale, transcript_head
from hermes_state import SessionDB


@pytest.fixture
def db(tmp_path):
    store = SessionDB(db_path=tmp_path / "state.db")
    store.create_session("s", source="cli")
    yield store
    store.close()


def _turn(db, user, assistant):
    db.append_message("s", "user", user)
    db.append_message("s", "assistant", assistant)


def test_checkpoint_is_stale_exactly_when_unseen_turns_or_rewrites_follow_it(db):
    _turn(db, "one", "reply one")
    head = transcript_head(db, "s")
    assert not binding_is_stale(db, "s", None)                        # legacy binding: unprovable, keeps resuming
    db.append_message("s", "user", "two")                             # the turn being submitted
    assert not binding_is_stale(db, "s", head)

    db.append_message("s", "assistant", "another runtime answered")
    db.append_message("s", "user", "three")
    assert binding_is_stale(db, "s", head)                            # an unseen turn sits between


def test_a_failed_turns_stranded_user_row_makes_the_binding_stale(db):
    _turn(db, "one", "reply one")
    head = transcript_head(db, "s")
    db.append_message("s", "user", "two, never answered")
    db.append_message("s", "user", "three")
    assert binding_is_stale(db, "s", head)


def test_a_rewound_checkpoint_row_is_stale_even_with_nothing_after_it(db):
    _turn(db, "one", "reply one")
    _turn(db, "two", "reply two")
    head = transcript_head(db, "s")
    db.rewind_user_turn("s", 0)                                       # truncation removes the row the native session saw
    db.append_message("s", "user", "fresh start")
    assert binding_is_stale(db, "s", head)
