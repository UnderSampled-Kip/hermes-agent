"""Each ring is its own session input: a second call in the same room still wakes Kip.

2026-11-25 19:19: Alex's call reached the call service as his call membership (no ring notification first), so no
call existed when the ring woke the room's session, and the wake's request id fell back to ``rtc-ring-<room>``. That
id was already in the session's admission store from the 15:14 call's ring, with another payload (its timestamp),
and the store refused it: ``admission_conflict``. Kip never got the ring; the call was answered without a brief.
"""

import asyncio

import pytest

from persistence import AuthorityRefusal
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_matrix_rtc_call_room import ROOM, _matrix_adapter


def _rings(n):
    adapter, _receipts, turns = _matrix_adapter()
    adapter._rtc.calls = {}  # the membership path: no call yet when the ring wakes the session

    async def run():
        for _ in range(n):
            await adapter._rtc_ring_wake(ROOM, "@owner:example.org")
    asyncio.run(run())
    return turns


def _admit(db, epoch, request_id, payload):
    record, _created = db.admissions.admit(epoch=epoch, principal_id="human", session_id="s", request_id=request_id,
                                           payload=payload)
    return record


@pytest.fixture
def store(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s", source="matrix")
    return db, db.runtime.begin_epoch(instance_id="test")  # closed by the imported close_storage_handles fixture


def test_the_old_room_keyed_id_is_refused_for_the_next_ring(store):
    db, epoch = store
    _admit(db, epoch, "rtc-ring-" + ROOM, {"text": "call:ringing", "timestamp": 1})
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        _admit(db, epoch, "rtc-ring-" + ROOM, {"text": "call:ringing", "timestamp": 2})


def test_rings_in_one_room_get_their_own_ids_and_are_all_admitted(store):
    db, epoch = store
    turns = _rings(3)
    ids = [t.message_id for t in turns]
    assert len(set(ids)) == 3 and all(i.startswith("rtc-ring-") and ROOM not in i for i in ids)
    assert all(t.text.startswith("[call_ringing] ") and "Alex is calling you now" in t.text for t in turns)
    for n, request_id in enumerate(ids):  # as the session admits them, each with its own payload
        assert _admit(db, epoch, request_id, {"text": "call:ringing", "timestamp": n}).request_id == request_id


@pytest.mark.asyncio
async def test_call_membership_changes_are_logged_with_who_is_left(caplog):
    """The 19:19 call ended "nobody eligible is on the call" with nothing in the log to say whose membership went
    or why. Every call-membership change is logged now, and the voice-stop line lists what Kip still sees."""
    import logging
    from plugins.platforms.matrix.rtc.service import MatrixRTCService, RTCConfig
    from tests.gateway.test_matrix_rtc import PEER, PEER_DEV, _Host, _member_evt
    from tests.gateway.test_matrix_rtc import ROOM as RTC_ROOM
    svc = MatrixRTCService(_Host(), RTCConfig(enabled=True))
    svc.joined[RTC_ROOM] = {PEER}
    with caplog.at_level(logging.INFO, logger="plugins.platforms.matrix.rtc.service"):
        await svc.on_member_event(_member_evt(PEER, PEER_DEV))
        assert svc._membership_summary(RTC_ROOM) == f"{PEER}/{PEER_DEV} compatibility active"
        await svc.on_member_event(_member_evt(PEER, PEER_DEV, content={}))  # he leaves
    text = caplog.text
    assert f"call membership of {PEER}/{PEER_DEV} in {RTC_ROOM} (compatibility, active)" in text
    assert f"call membership of {PEER}/{PEER_DEV} in {RTC_ROOM} ended (left)" in text
    assert svc._membership_summary(RTC_ROOM) == "none"
    await svc.close()
