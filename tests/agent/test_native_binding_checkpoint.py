"""A native session binding (Claude session / Codex thread) is stamped with the newest Hermes transcript row it has
seen. A real storage interface handle; the cursor must follow the persisted rows, not a message count, so compaction, rewind and
another runtime's turns all read as stale while the turn being submitted never does."""

import pytest

from agent.runtime_history_seed import binding_is_stale, transcript_head
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, "s", "cli")
    yield store
    store.close()


def _append(db, role, content):
    seed_messages(db, "s", {"role": role, "content": content})


def _turn(db, user, assistant):
    _append(db, "user", user)
    _append(db, "assistant", assistant)


def test_checkpoint_is_stale_exactly_when_unseen_turns_or_rewrites_follow_it(db):
    _turn(db, "one", "reply one")
    head = transcript_head(db, "s")
    assert not binding_is_stale(db, "s", None)                        # legacy binding: unprovable, keeps resuming
    _append(db, "user", "two")                             # the turn being submitted
    assert not binding_is_stale(db, "s", head)

    _append(db, "assistant", "another runtime answered")
    _append(db, "user", "three")
    assert binding_is_stale(db, "s", head)                            # an unseen turn sits between


def test_a_failed_turns_stranded_user_row_makes_the_binding_stale(db):
    _turn(db, "one", "reply one")
    head = transcript_head(db, "s")
    _append(db, "user", "two, never answered")
    _append(db, "user", "three")
    assert binding_is_stale(db, "s", head)


def test_a_rewound_checkpoint_row_is_stale_even_with_nothing_after_it(db):
    _turn(db, "one", "reply one")
    _turn(db, "two", "reply two")
    head = transcript_head(db, "s")
    db.messages.rewind_user_turn("s", 0)                                       # truncation removes the row the native session saw
    _append(db, "user", "fresh start")
    assert binding_is_stale(db, "s", head)
