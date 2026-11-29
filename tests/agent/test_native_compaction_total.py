"""/context's "Compactions so far" is the whole conversation's count, across runtimes and native sessions.

Matrix incident (2026-10-29): a conversation compacted 10 times on Codex (6 on its first thread, 4 on the thread a
reseed replaced it with), then switched to Claude Code. /context showed "Compactions so far: 0", because the count was
read only from the native session the active runtime has bound, and that Claude session had not compacted yet.

The count is now the conversation's: every native session it has bound counts once, by the runtime's own durable
record (so only committed compactions count, automatic and manual alike). That covers the binding each runtime left
behind at a runtime switch, the sessions a runtime replaced (their count is kept when the binding moves), and the
compression continuations of the Hermes session. A real storage interface handle, fake runtimes whose vendor records are a dict.
"""
from types import SimpleNamespace

import pytest

from agent import agent_runtime
from agent.native_runtime_host import NativeHost, NativeRuntime, native_compaction_boundaries, native_status_subject

# What each fake vendor's own durable history records: native session id -> committed compaction boundaries.
RECORDS: dict[str, int] = {}


class _Native(NativeRuntime):
    session_attr = "_fake_native_session"

    def eligible(self, provider, requested_provider=""):
        return False

    def compaction_boundaries(self, host):
        bound = host.binding_get(self.native_session_key)
        if not isinstance(bound, str) or bound not in RECORDS:
            return None
        return RECORDS[bound], f"{self.display_name} session {bound}"


class _Codexish(_Native):
    name = api_mode = "fake_codex"
    display_name = "FakeCodex"
    native_session_key = "fake_thread_id"


class _Claudeish(_Native):
    name = api_mode = "fake_claude"
    display_name = "FakeClaude"
    native_session_key = "fake_session_id"


class _Legacy(_Native):
    """A plugin that names no native session key: only its bound session counts, as before."""
    name = api_mode = "fake_legacy"
    display_name = "FakeLegacy"

    def compaction_boundaries(self, host):
        bound = host.binding_get("legacy_id")
        return (RECORDS[bound], f"FakeLegacy session {bound}") if bound in RECORDS else None


@pytest.fixture(autouse=True)
def runtimes(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    found = {cls.name: cls() for cls in (_Codexish, _Claudeish, _Legacy)}
    for runtime in found.values():
        agent_runtime.register_runtime(runtime)
    RECORDS.clear()
    yield found
    RECORDS.clear()


@pytest.fixture
def db(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "matrix")
    yield db
    db.close()


def _agent(db, api_mode, session_id="s1"):
    return SimpleNamespace(api_mode=api_mode, provider="p", model="m", session_id=session_id, _session_db=db)


def _count(target):
    found = native_compaction_boundaries(target)
    return None if found is None else found[0]


def _bind(db, runtimes, api_mode, value, session_id="s1"):
    """The runtime rebinding its native session the way the plugins do: through ``NativeHost.binding_patch``."""
    runtime = runtimes[api_mode]
    NativeHost(_agent(db, api_mode, session_id), runtime).binding_patch(
        {runtime.native_session_key: value, f"{api_mode}_checkpoint_row": 7})


def test_after_a_runtime_switch_the_previous_runtimes_compactions_still_count(db, runtimes):
    RECORDS.update({"codex-thread-2": 4, "claude-1": 0})
    db.sessions.patch_model_config("s1", {"fake_thread_id": "codex-thread-2", "fake_session_id": "claude-1"})

    assert _count(_agent(db, "fake_claude")) == 4  # was 0: only the Claude session was read
    RECORDS["claude-1"] = 1  # Claude compacts once, manually or on its own
    assert _count(_agent(db, "fake_claude")) == 5
    assert _count(_agent(db, "fake_codex")) == 5  # the same total from either runtime


def test_a_conversation_with_no_resident_agent_reads_the_same_total_without_writing(db, runtimes):
    RECORDS.update({"codex-thread-2": 4, "claude-1": 1})
    db.sessions.patch_model_config("s1", {"fake_thread_id": "codex-thread-2", "fake_session_id": "claude-1"})
    before = db.sessions.get("s1").model_config_json
    subject = native_status_subject({"api_mode": "fake_claude", "provider": "p"}, model="m", session_id="s1",
                                    session_db=db, policy=None)

    assert _count(subject) == 5
    assert db.sessions.get("s1").model_config_json == before


def test_a_replaced_native_session_keeps_its_compactions_in_the_total(db, runtimes):
    RECORDS.update({"codex-thread-1": 6})
    _bind(db, runtimes, "fake_codex", "codex-thread-1")
    assert _count(_agent(db, "fake_codex")) == 6

    _bind(db, runtimes, "fake_codex", "codex-thread-2")  # e.g. a seeded thread after Hermes turns it missed
    RECORDS["codex-thread-2"] = 4
    assert _count(_agent(db, "fake_codex")) == 10

    RECORDS["claude-1"] = 0
    _bind(db, runtimes, "fake_claude", "claude-1")
    assert _count(_agent(db, "fake_claude")) == 10


def test_a_session_counts_once_however_often_it_is_rebound_or_read(db, runtimes):
    RECORDS.update({"codex-thread-1": 6, "codex-thread-2": 4})
    _bind(db, runtimes, "fake_codex", "codex-thread-1")
    _bind(db, runtimes, "fake_codex", "codex-thread-1")  # a checkpoint update keeps the same session
    _bind(db, runtimes, "fake_codex", "codex-thread-2")
    _bind(db, runtimes, "fake_codex", "codex-thread-1")  # bound again: counted live, not also as retired
    assert _count(_agent(db, "fake_codex")) == 10
    RECORDS["codex-thread-1"] = 7  # it compacts again while bound
    assert _count(_agent(db, "fake_codex")) == 11
    _bind(db, runtimes, "fake_codex", None)  # cleared: its count is kept, at its latest figure
    assert _count(_agent(db, "fake_codex")) == 11
    assert _count(_agent(db, "fake_codex")) == 11


def test_a_failed_attempt_that_records_nothing_changes_nothing(db, runtimes):
    """Only the runtime's own record of a committed compaction counts; a session with no record counts as none."""
    _bind(db, runtimes, "fake_codex", "codex-thread-1")  # no rollout yet
    _bind(db, runtimes, "fake_codex", "codex-thread-2")
    RECORDS["codex-thread-2"] = 2
    assert _count(_agent(db, "fake_codex")) == 2


def test_compression_continuations_of_the_hermes_session_count_once(db, runtimes):
    RECORDS.update({"codex-thread-1": 6, "codex-thread-2": 4, "claude-1": 1})
    db.patch_session_model_config("s1", {"fake_thread_id": "codex-thread-1"})
    db.end_session("s1", "compression")
    db.create_session("s2", "matrix", parent_session_id="s1")
    # The continuation carries the same thread and a later one, and its Claude session.
    db.patch_session_model_config("s2", {"fake_thread_id": "codex-thread-1"})
    _bind(db, runtimes, "fake_codex", "codex-thread-2", session_id="s2")
    _bind(db, runtimes, "fake_claude", "claude-1", session_id="s2")

    assert _count(_agent(db, "fake_claude", "s2")) == 11


def test_a_new_conversation_starts_from_zero(db, runtimes):
    RECORDS.update({"codex-thread-1": 6, "claude-2": 0})
    db.patch_session_model_config("s1", {"fake_thread_id": "codex-thread-1"})
    db.end_session("s1", "session_reset")
    db.create_session("s2", "matrix", parent_session_id="s1")  # /new
    _bind(db, runtimes, "fake_claude", "claude-2", session_id="s2")

    assert _count(_agent(db, "fake_claude", "s2")) == 0


def test_a_failing_runtime_read_drops_only_its_own_share(db, runtimes, monkeypatch):
    RECORDS.update({"codex-thread-2": 4, "claude-1": 1})
    db.patch_session_model_config("s1", {"fake_thread_id": "codex-thread-2", "fake_session_id": "claude-1"})

    def broken(host):
        raise OSError("rollout unreadable")
    monkeypatch.setattr(runtimes["fake_codex"], "compaction_boundaries", broken)
    assert _count(_agent(db, "fake_claude")) == 1


def test_a_failing_count_never_blocks_the_rebinding(db, runtimes, monkeypatch):
    RECORDS["codex-thread-1"] = 6
    _bind(db, runtimes, "fake_codex", "codex-thread-1")

    def broken(host):
        raise OSError("rollout unreadable")
    monkeypatch.setattr(runtimes["fake_codex"], "compaction_boundaries", broken)
    _bind(db, runtimes, "fake_codex", "codex-thread-2")
    assert db.get_session_model_config_value("s1", "fake_thread_id") == "codex-thread-2"


def test_a_runtime_naming_no_native_session_key_counts_its_bound_session_as_before(db, runtimes):
    RECORDS.update({"legacy-1": 3, "codex-thread-2": 4})
    db.patch_session_model_config("s1", {"legacy_id": "legacy-1", "fake_thread_id": "codex-thread-2"})
    assert native_compaction_boundaries(_agent(db, "fake_legacy")) == (3, "FakeLegacy session legacy-1")


def test_an_ordinary_route_has_no_native_count(db, runtimes):
    RECORDS["codex-thread-2"] = 4
    db.patch_session_model_config("s1", {"fake_thread_id": "codex-thread-2"})
    assert native_compaction_boundaries(_agent(db, "chat_completions")) is None
