"""MatrixRTC roster: who Kip hears and speaks to is the room's authenticated call membership, not an allowlist.

Hear/speak: any joined member of the call's room (DM, group or dedicated call room) with an active MatrixRTC
membership on a device whose Olm identity matches and that its owner cross-signed (MSC4153). Call control
(accept / hang up / start) stays with users the gateway authorizes in that room.
"""

import time
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import protocol as p
from plugins.platforms.matrix.rtc.service import CallError
from tests.gateway.test_matrix_rtc import (DEV, ME, PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _review_service,
                                           _ReviewHost, _ring)

BOB, BOB_DEV = "@bob:example.org", "BOBDEV"  # a room member who is NOT on the gateway allowlist
EVE, EVE_DEV = "@eve:evil.org", "EVEDEV"  # not a member of the room


class _GroupHost(_ReviewHost):
    def __init__(self, members=(ME, PEER, BOB), **kw):
        super().__init__(members=members, **kw)

    async def _is_dm_room(self, room_id):
        return False


def _room_member(user, membership, room=ROOM):
    return SimpleNamespace(room_id=room, sender=user, state_key=user, content={"membership": membership},
                           event_id="$rm", timestamp=0)


def _key(user, device, index=0, fill=b"k"):
    return SimpleNamespace(sender=user, sender_key=device, content=p.keys_content(
        room_id=ROOM, user_id=user, device_id=device, index=index, key=fill * 32))


def _sent_to(host):
    return {(u, d) for u, d, _ in host._client.crypto.sent}


async def _members_pushed(consumers):
    """The identities the gateway last told the consumer it may hear."""
    import asyncio
    import json
    reader = consumers[-1][1]
    last = None
    while True:
        try:
            line = await asyncio.wait_for(reader.readline(), 0.05)
        except asyncio.TimeoutError:
            return last
        msg = json.loads(line)
        if msg.get("type") == "members":
            last = set(msg["identities"])


@pytest.mark.asyncio
async def test_a_joined_member_who_is_not_allowlisted_is_heard_and_keyed_in_a_group_call():
    host, svc, consumers = _review_service(host=_GroupHost())
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    call = svc.calls[ROOM]
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob joins the call later
    assert call.state == "active"
    assert (BOB, BOB_DEV) in _sent_to(host) and (PEER, PEER_DEV) in _sent_to(host)
    await svc.on_keys(_key(BOB, BOB_DEV))
    assert f"{BOB}:{BOB_DEV}" in call.remote_keys
    assert await _members_pushed(consumers) == {f"{PEER}:{PEER_DEV}", f"{BOB}:{BOB_DEV}"}
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_call_membership_from_someone_not_joined_to_the_room_is_never_heard():
    host, svc, consumers = _review_service(host=_GroupHost())
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    call = svc.calls[ROOM]
    await svc.on_member_event(_member_evt(EVE, EVE_DEV))  # membership state without room membership
    await svc.on_keys(_key(EVE, EVE_DEV))
    assert call.state == "active" and (EVE, EVE_DEV) not in _sent_to(host)
    assert f"{EVE}:{EVE_DEV}" not in call.remote_keys
    assert f"{EVE}:{EVE_DEV}" not in (await _members_pushed(consumers) or set())
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_leaving_the_room_revokes_hearing_and_rotates_the_key_away_from_the_leaver():
    host, svc, consumers = _review_service(host=_GroupHost())
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    call = svc.calls[ROOM]
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await svc.on_keys(_key(BOB, BOB_DEV))
    before = len(host._client.crypto.sent)
    await svc.on_room_member(_room_member(BOB, "leave"))  # kicked/left; his call membership never retracted
    assert f"{BOB}:{BOB_DEV}" not in call.remote_keys
    assert await _members_pushed(consumers) == {f"{PEER}:{PEER_DEV}"}
    rotated = host._client.crypto.sent[before:]
    assert rotated and {(u, d) for u, d, _ in rotated} == {(PEER, PEER_DEV)}  # the new key never reaches Bob
    await svc.on_keys(_key(BOB, BOB_DEV, index=1))
    assert f"{BOB}:{BOB_DEV}" not in call.remote_keys
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_verified_late_room_join_admits_a_call_membership_that_arrived_first():
    from mautrix.types import TrustState  # added to the room after the session started: needs a verified device
    host, svc, consumers = _review_service(host=_GroupHost(members=(ME, PEER),
                                                           trust={(BOB, BOB_DEV): TrustState.CROSS_SIGNED_TRUSTED}))
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # call membership seen before his room join
    assert (BOB, BOB_DEV) not in _sent_to(host)
    await svc.on_room_member(_room_member(BOB, "join"))
    assert (BOB, BOB_DEV) in _sent_to(host)
    assert f"{BOB}:{BOB_DEV}" in await _members_pushed(consumers)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_hearing_is_not_control_only_authorized_users_accept_or_hang_up():
    host, svc, consumers = _review_service(host=_GroupHost())
    await _ring(svc)
    with pytest.raises(CallError):
        await svc.accept(ROOM, requested_by=BOB)
    await svc.accept(ROOM, requested_by=PEER)
    with pytest.raises(CallError):
        await svc.hangup(ROOM, requested_by=BOB)
    with pytest.raises(CallError):
        await svc.start_call("!other:example.org", requested_by=BOB)
    assert svc.calls[ROOM].state == "active"
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_an_authorized_user_can_bring_kip_into_a_call_others_started_in_a_dedicated_call_room():
    host, svc, consumers = _review_service(host=_GroupHost())
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob is in the room's call; nobody rang Kip
    await svc.accept(ROOM, requested_by=PEER)
    call = svc.calls[ROOM]
    assert call.state == "active" and (BOB, BOB_DEV) in _sent_to(host)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_devices_their_owner_never_cross_signed_still_get_no_media_key():
    from mautrix.types import TrustState
    host, svc, consumers = _review_service(host=_GroupHost(trust={(BOB, BOB_DEV): TrustState.UNVERIFIED}))
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await svc.on_keys(_key(BOB, BOB_DEV))
    assert (BOB, BOB_DEV) not in _sent_to(host) and f"{BOB}:{BOB_DEV}" not in svc.calls[ROOM].remote_keys
    _end_tasks(svc)


CAROL, CAROL_DEV = "@carol:example.org", "CAROLDEV"  # added to the room after Kip's call session started
DAN, DAN_DEV = "@dan:example.org", "DANDEV"


@pytest.mark.asyncio
async def test_a_member_added_after_the_session_started_is_not_heard_or_keyed_unless_verified():
    """Prior room members (joined when Kip's session started) take part with an owner-cross-signed device; anyone
    added to the room later also needs a verified device: Kip verified its user (CROSS_SIGNED_TRUSTED) or the
    device itself (VERIFIED). Enforced at media admission: no key either way, not on the hearing list."""
    from mautrix.types import TrustState
    host, svc, consumers = _review_service(host=_GroupHost(trust={(DAN, DAN_DEV): TrustState.CROSS_SIGNED_TRUSTED}))
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    call = svc.calls[ROOM]
    for user, dev in ((CAROL, CAROL_DEV), (DAN, DAN_DEV)):
        await svc.on_room_member(_room_member(user, "join"))
        await svc.on_member_event(_member_evt(user, dev))
        await svc.on_keys(_key(user, dev))
    assert (CAROL, CAROL_DEV) not in _sent_to(host) and f"{CAROL}:{CAROL_DEV}" not in call.remote_keys
    assert (DAN, DAN_DEV) in _sent_to(host) and f"{DAN}:{DAN_DEV}" in call.remote_keys
    heard = await _members_pushed(consumers)
    assert f"{DAN}:{DAN_DEV}" in heard and f"{CAROL}:{CAROL_DEV}" not in heard
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_prior_membership_is_the_room_at_session_start_not_who_entered_the_call_first():
    host, svc, consumers = _review_service(host=_GroupHost(members=(ME, PEER, BOB)))
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)  # Bob is in the room but not (yet) in the call
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    assert (BOB, BOB_DEV) in _sent_to(host)
    await svc.on_room_member(_room_member(BOB, "leave"))
    await svc.on_room_member(_room_member(BOB, "join"))  # re-added during the session: now a newcomer
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    assert f"{BOB}:{BOB_DEV}" not in (await _members_pushed(consumers) or set())
    _end_tasks(svc)
