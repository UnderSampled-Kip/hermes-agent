"""A native worker's background lease is issued by the running claim that launches it, with no storage read under the
session's event lock (``persistence.core.io_guard`` raises in tests). It used to read the claim's generation under that
lock, so under the guard no lease was ever issued and every post-final worker ask was declined as unowned."""
import types

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def _authority(tmp_path):
    db = open_persistence(profile_scope(home=tmp_path / "lease"))
    seed_session(db, "s", "local")
    epoch = db.runtime.begin_epoch(instance_id="lease")
    authority = SessionAuthority(types.SimpleNamespace(_draining=False), profile_id="p", instance_id="lease",
                                 persistence=db, epoch=epoch)
    authority.sessions["s"] = LiveSession(None, "route")
    db.admissions.admit(epoch=epoch, principal_id="operator", session_id="s", request_id="parent",
                        payload={"text": "launch"})
    claim = db.admissions.claim(epoch=epoch, session_id="s")
    return authority, db, epoch, claim


def test_the_running_claim_issues_a_lease_without_storage_io_under_the_event_lock(tmp_path):
    authority, _db, _epoch, claim = _authority(tmp_path)
    assert authority.executing.get("s") is None  # the storage fallback, not the in-memory fast path
    lease = authority.open_background_lease("s", claim.generation, "route")
    try:
        assert lease.valid() and authority.background_leases == {lease.id: lease}
    finally:
        authority.revoke_background_lease(lease)
    assert not lease.valid() and not authority.background_leases


def test_a_settled_or_foreign_generation_issues_no_lease(tmp_path):
    authority, db, epoch, claim = _authority(tmp_path)
    with pytest.raises(AuthorityRefusal):
        authority.open_background_lease("s", claim.generation + 1, "route")
    db.admissions.settle(epoch=epoch, admission_id=claim.admission_id, generation=claim.generation,
                         outcome="completed")
    with pytest.raises(AuthorityRefusal):
        authority.open_background_lease("s", claim.generation, "route")
    assert not authority.background_leases
