"""Auto-join: "if I'm in the call, then you join."

When a user on ``rtc_auto_join_users`` has an authenticated, active MatrixRTC membership in a room Kip is
already joined to and allowed to use (DM or group, whoever started the call), Kip joins without a ring or a
``!call accept``. Gate: the user is authorized for call control and joined; the room passes the room allowlist
and is end-to-end encrypted; every device they are in the call with is owner-cross-signed; Kip has no live call
there. One join per call, however many membership events or rings arrive; after a hangup, a refresh of the
same membership does not pull Kip back in. Joining confers no approval authority, and the roster, key and
room-authorization rules are unchanged.
"""

import asyncio
import dataclasses

import pytest

from plugins.platforms.matrix.rtc import protocol as p
from tests.gateway.test_matrix_rtc import (ME, PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _review_service,
                                           _ReviewHost, _ring)
from tests.gateway.test_matrix_rtc_roster import BOB, BOB_DEV, _sent_to
from tests.waiting import async_wait_until


class _RoomHost(_ReviewHost):
    def __init__(self, members=(ME, PEER, BOB), encrypted=True, allowed=True, authorized=(PEER,), **kw):
        super().__init__(members=members, **kw)
        self.encrypted, self.allowed, self._allowed_user_ids = encrypted, allowed, set(authorized)

    async def _is_dm_room(self, room_id):
        return False  # a group room

    async def _rtc_room_encrypted(self, room_id):
        return self.encrypted

    async def _is_allowed_matrix_room_event(self, room_id):
        return self.allowed


def _svc(host, auto=(PEER,)):
    _, svc, consumers = _review_service(host=host)
    svc.config = dataclasses.replace(svc.config, auto_accept_users=frozenset(auto))
    return svc, consumers


async def _settle():
    await asyncio.sleep(0.3)


@pytest.mark.asyncio
async def test_kip_joins_a_group_call_owner_is_in_without_a_ring_or_accept():
    host = _RoomHost()
    svc, consumers = _svc(host)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob started the call
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # Alex joins it; nobody rings Kip
    await _settle()
    call = svc.calls[ROOM]
    assert call.state in {"calling", "active"} and call.controller == PEER and len(consumers) == 1
    assert {(PEER, PEER_DEV), (BOB, BOB_DEV)} <= _sent_to(host)  # normal roster keying for every eligible member
    assert not any("!call accept" in n for n in host.notices)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_call_with_only_other_people_in_it_is_not_joined():
    host = _RoomHost(authorized=(PEER, BOB))
    svc, consumers = _svc(host)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # authorized, but not on the auto-join list
    await _settle()
    assert ROOM not in svc.calls and not consumers
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_repeated_memberships_and_a_ring_still_join_once():
    host = _RoomHost()
    svc, consumers = _svc(host)
    for _ in range(3):
        await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # refreshes / a second device
    await _ring(svc)  # and he rings too
    await _settle()
    assert len(consumers) == 1 and svc.calls[ROOM].state in {"calling", "active"}
    assert not any("!call accept" in n for n in host.notices)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_after_a_hangup_the_same_membership_does_not_pull_kip_back_in():
    host = _RoomHost()
    svc, consumers = _svc(host)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await _settle()
    await svc.hangup(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # Element refreshes his membership
    await _settle()
    assert svc.calls[ROOM].state == "ended" and len(consumers) == 1
    leave = p.member_state_key(PEER, PEER_DEV)
    from types import SimpleNamespace
    await svc.on_member_event(SimpleNamespace(room_id=ROOM, sender=PEER, state_key=leave, content={},
                                              event_id="$l", timestamp=0))  # he leaves the call
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # and starts a new one later
    await _settle()
    assert svc.calls[ROOM].state in {"calling", "active"} and len(consumers) == 2
    _end_tasks(svc)


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["unencrypted", "room_not_allowed", "unverified_device", "not_authorized"])
async def test_no_auto_join_when_a_gate_fails(why):
    from mautrix.types import TrustState
    host = _RoomHost(encrypted=why != "unencrypted", allowed=why != "room_not_allowed",
                     authorized=() if why == "not_authorized" else (PEER,),
                     trust={(PEER, PEER_DEV): TrustState.UNVERIFIED} if why == "unverified_device" else None)
    svc, consumers = _svc(host)
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await _settle()
    assert not consumers and (ROOM not in svc.calls or svc.calls[ROOM].state != "active")
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_manual_accept_still_rings_for_callers_not_on_the_list():
    host = _RoomHost(members=(ME, BOB), authorized=(PEER, BOB))
    svc, consumers = _svc(host)
    await _ring(svc, sender=BOB)
    await _settle()
    assert svc.calls[ROOM].state == "ringing" and not consumers
    assert any("!call accept" in n for n in host.notices)
    _end_tasks(svc)


def test_auto_join_reads_its_own_key_so_an_older_stage_never_inherits_it(monkeypatch, caplog):
    """Older stages read ``rtc_auto_accept_users`` with ring-only, encryption-unchecked semantics. This build reads
    only ``rtc_auto_join_users``, so a rollback to an older stage simply finds no auto-answer list."""
    from plugins.platforms.matrix.rtc.service import RTCConfig
    for name in ("MATRIX_RTC_AUTO_JOIN_USERS", "MATRIX_RTC_AUTO_ACCEPT_USERS"):
        monkeypatch.delenv(name, raising=False)
    assert RTCConfig.from_env({"rtc_auto_join_users": PEER}).auto_accept_users == frozenset({PEER})
    with caplog.at_level("WARNING"):
        assert RTCConfig.from_env({"rtc_auto_accept_users": PEER}).auto_accept_users == frozenset()
    assert any("rtc_auto_join_users" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_an_outgoing_call_keeps_ringing_until_answered_or_the_ring_timeout(monkeypatch):
    """Live (stage g): Kip rang, nobody had joined yet, and the 8 s 'alone' grace hung up the call before Alex
    could answer. While an outgoing call rings, only the ring timeout ends it; the alone grace applies once
    someone has been in the call."""
    from plugins.platforms.matrix.rtc import service as S
    monkeypatch.setattr(S, "ALONE_GRACE_S", 0.1)
    host = _RoomHost(members=(ME, PEER))
    svc, consumers = _svc(host, auto=())
    svc.config = dataclasses.replace(svc.config, ring_timeout_s=0.6)
    await svc.start_call(ROOM, requested_by=PEER)
    await asyncio.sleep(0.3)  # health: allow HX013 -- well past the alone grace, inside the ring timeout: still ringing
    assert svc.calls[ROOM].state == "calling"
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # Alex answers
    assert svc.calls[ROOM].state == "active"
    leave = p.member_state_key(PEER, PEER_DEV)
    from types import SimpleNamespace
    await svc.on_member_event(SimpleNamespace(room_id=ROOM, sender=PEER, state_key=leave, content={},
                                              event_id="$l", timestamp=0))  # and later leaves
    await async_wait_until(lambda: svc.calls[ROOM].state == "ended", timeout=5)
    assert svc.calls[ROOM].state == "ended" and svc.calls[ROOM].ended_reason == "everyone else left"
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_an_unanswered_outgoing_call_ends_at_the_ring_timeout(monkeypatch):
    from plugins.platforms.matrix.rtc import service as S
    monkeypatch.setattr(S, "ALONE_GRACE_S", 0.1)
    host = _RoomHost(members=(ME, PEER))
    svc, consumers = _svc(host, auto=())
    svc.config = dataclasses.replace(svc.config, ring_timeout_s=0.4)
    await svc.start_call(ROOM, requested_by=PEER)
    await async_wait_until(lambda: svc.calls[ROOM].state == "ended", timeout=5)
    assert svc.calls[ROOM].state == "ended" and svc.calls[ROOM].ended_reason == "no answer"
    _end_tasks(svc)
