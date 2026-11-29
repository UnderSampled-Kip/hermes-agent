"""The /context auto-compaction line of a native runtime: what the runtime reported or was configured with always wins
over a plugin's source-derived default, which is shown with its derivation; and a conversation with no resident agent
is read through a subject that starts nothing and cannot write its native binding (2026-10-29, Matrix /context)."""
from types import SimpleNamespace

import pytest

from agent import agent_runtime
from agent.auto_compaction import AutoCompactionPolicy, CompactionReadback, status_line
from agent.native_runtime_host import NativeRuntime, native_compaction_boundaries, native_status_subject

DERIVED = "derived from the Example 1.2.3 source rule; may change in other versions"


class _Reporting(NativeRuntime):
    name = api_mode = "example_native"
    display_name = "Example"
    session_attr = "_example_session"

    def __init__(self):
        self.readback = CompactionReadback()

    def eligible(self, provider, requested_provider=""):
        return False

    def compaction_readback(self, host):
        try:
            host.binding_patch({"example_id": "rebound"})  # a status read must never reach the store
        except Exception:
            pass
        return self.readback

    def compaction_boundaries(self, host):
        bound = host.binding_get("example_id")
        return (3, f"Example session {bound}") if bound else None


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(agent_runtime._runtime_registry, "_providers", dict(agent_runtime._runtime_registry._providers))
    registered = _Reporting()
    agent_runtime.register_runtime(registered)
    return registered


def _agent(policy=None):
    return SimpleNamespace(api_mode="example_native", model="m", session_id=None,
                           auto_compaction_policy=policy or AutoCompactionPolicy("native", None, "runtime default",
                                                                                 "example_native"))


@pytest.mark.parametrize("readback, policy_limit, shown, hidden", [
    (CompactionReadback(threshold=967000, window=1000000, default=450000, default_source=DERIVED), None,
     "Auto-compacts at: 967,000 tokens (reported by Example)", "450,000"),
    (CompactionReadback(config_limit=170000, default=450000, default_source=DERIVED), None,
     "Auto-compacts at: 170,000 tokens (Example config;", "450,000"),
    (CompactionReadback(default=450000, default_source=DERIVED), 200000, "Auto-compacts at: 200,000 tokens (compression.threshold_tokens;",
     "450,000"),
    (CompactionReadback(window=475000, default=450000, default_source=DERIVED), None,
     f"Auto-compacts at: 450,000 tokens ({DERIVED})", "not reported"),
    (CompactionReadback(window=475000, default=450000), None, "Auto-compaction: Example decides when (threshold "
     "not reported)", "450,000"),  # a default without its derivation is never shown
])
def test_reported_and_configured_limits_win_and_a_derived_default_names_its_source(runtime, readback, policy_limit,
                                                                                   shown, hidden):
    runtime.readback = readback
    line = status_line(_agent(AutoCompactionPolicy("native", policy_limit, "compression.auto", "example_native")
                              if policy_limit else None))
    assert shown in line and hidden not in line


def test_status_subject_of_an_agentless_conversation_reads_bindings_but_cannot_write_them(runtime, tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s1", "matrix")
        db.sessions.patch_model_config("s1", {"example_id": "native-1"})
        before = db.sessions.get("s1").model_config_json
        policy = AutoCompactionPolicy("native", None, "runtime default", "example_native")
        assert native_status_subject({"api_mode": "chat_completions"}, model="m", session_id="s1", session_db=db,
                                     policy=policy) is None  # an ordinary route has no native status
        subject = native_status_subject({"api_mode": "example_native", "provider": "p"}, model="m",
                                        session_id="s1", session_db=db, policy=policy)
        runtime.readback = CompactionReadback(default=450000, default_source=DERIVED)

        assert "450,000" in status_line(subject)
        assert native_compaction_boundaries(subject) == (3, "Example session native-1")
        assert db.sessions.get("s1").model_config_json == before
        assert getattr(subject, runtime.session_attr, None) is None  # no native session was started
    finally:
        db.close()


def test_automatic_compaction_off_reads_as_text_not_its_catalog_key(runtime):
    """An unquoted YAML ``off:`` key loads as boolean False, so /context showed ``compression.auto.off``."""
    line = status_line(_agent(AutoCompactionPolicy("off", None, "compression.auto", "example_native")))
    assert line == "Auto-compaction: off (/compress still works)"
