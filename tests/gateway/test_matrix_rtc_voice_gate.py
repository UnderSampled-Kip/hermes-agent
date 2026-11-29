"""The voice (LiveKit media plus the provider session, e.g. GPT-Live) runs only while anyone eligible is on the call.

Requirement (UnderSampled): GPT-Live must not depend on the owner joining. Once Kip is in a call, the voice runs whenever any eligible
participant is on it (room-joined, active call membership, prior member or verified newcomer, trusted device),
whoever placed, accepted or auto-joined the call; his presence only decides auto-join. Ringing needs only the
Matrix side, so the consumer idles unconnected (no media, no provider session) while ringing or unanswered. When
Alex leaves and someone eligible remains, the same consumer and session keep talking; when the last eligible
participant leaves, it is closed and Kip stays in the call. Peers who are not eligible (not in the room, an
unverified device, an unverified newcomer) never start the voice or keep it open. Nothing reaches an unconnected
consumer, and a request still in flight when the voice stops is answered in text, never spoken into a later session.
"""

import asyncio
import dataclasses
import json
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import protocol as p
from tests.gateway.test_matrix_rtc import ME, PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _review_service, _ReviewHost
from tests.gateway.test_matrix_rtc_autoanswer import _RoomHost
from tests.gateway.test_matrix_rtc_roster import BOB, BOB_DEV, CAROL, CAROL_DEV, EVE, EVE_DEV, _room_member
from tests.waiting import async_wait_until


async def _read(consumer, wait=0.1):
    """Everything the gateway has written to this consumer so far."""
    out = []
    while True:
        try:
            line = await asyncio.wait_for(consumer[1].readline(), wait)
        except asyncio.TimeoutError:
            return out
        if not line:
            return out
        out.append(json.loads(line))


def _connected(messages):
    return any(m["type"] == "connect" for m in messages)


def _leave(user, device):
    return SimpleNamespace(room_id=ROOM, sender=user, state_key=p.member_state_key(user, device), content={},
                           event_id="$l", timestamp=0)


def _live(consumers):
    return [c for c in consumers if not c[0]._closed]


def _group(auto=(PEER,), authorized=(PEER, BOB), slow=0.0):
    _, svc, consumers = _review_service(host=_RoomHost(authorized=authorized), slow=slow)
    svc.config = dataclasses.replace(svc.config, auto_accept_users=frozenset(auto))
    return svc, consumers


def _voice(svc, state):
    return lambda: svc.calls[ROOM].voice == state


async def _quiet_window():
    await asyncio.sleep(0.3)  # health: allow HX013 -- asserting that nothing starts during a window


@pytest.mark.asyncio
async def test_kip_rings_without_opening_the_voice_until_owner_answers_and_stops_it_when_he_leaves():
    host, svc, consumers = _review_service(host=_ReviewHost(members=(ME, PEER)))
    await svc.start_call(ROOM, requested_by=PEER)
    await _quiet_window()  # ringing: Kip's membership and the notification are out
    assert svc.calls[ROOM].state == "calling" and len(consumers) == 1
    assert not _connected(await _read(consumers[0]))  # idle: no media, no provider session
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # he answers
    await async_wait_until(_voice(svc, "on"), timeout=5)
    assert _connected(await _read(consumers[0])) and svc.calls[ROOM].state == "active"
    await svc.on_member_event(_leave(PEER, PEER_DEV))
    await async_wait_until(lambda: consumers[0][0]._closed, timeout=5)  # at once, not after the alone grace
    assert svc.calls[ROOM].state == "active"
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_an_unanswered_call_never_opens_the_voice():
    host, svc, consumers = _review_service(host=_ReviewHost(members=(ME, PEER)))
    svc.config = dataclasses.replace(svc.config, ring_timeout_s=0.3)
    await svc.start_call(ROOM, requested_by=PEER)
    await async_wait_until(lambda: svc.calls[ROOM].state == "ended", timeout=5)
    assert svc.calls[ROOM].ended_reason == "no answer"
    assert not [c for c in consumers if _connected(await _read(c))] and not _live(consumers)
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_owner_leaving_keeps_the_same_session_for_others_and_the_last_one_leaving_stops_it():
    svc, consumers = _group()
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # Kip auto-joins for Alex
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].voice == "on", timeout=5)
    call = svc.calls[ROOM]
    assert _connected(await _read(consumers[0]))
    call.pending["rtc-1"] = "d1"  # a request asked on the call, still being answered
    await svc.on_member_event(_leave(PEER, PEER_DEV))  # Alex leaves; Bob stays
    await _quiet_window()
    assert call.state == "active" and call.voice == "on" and len(consumers) == 1 and _live(consumers) == consumers
    assert not _connected(await _read(consumers[0]))  # the same session: no restart, no second connect
    assert svc.note_reply("rtc-1", "Your answer.") is True  # still spoken on the call
    await svc.on_member_event(_leave(BOB, BOB_DEV))  # the last eligible participant leaves
    await async_wait_until(lambda: not _live(consumers), timeout=5)
    assert call.voice == "off" and svc.note_reply("rtc-1", "Late.") is False
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_group_call_owner_accepted_without_joining_talks_to_whoever_eligible_is_on_it():
    svc, consumers = _group(auto=())
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await svc.on_notification(SimpleNamespace(room_id=ROOM, sender=BOB, event_id="$n", content=p.notification_content("$m")))
    await svc.accept(ROOM, requested_by=PEER)  # "!call accept" typed by Alex, who is not on the call himself
    await async_wait_until(_voice(svc, "on"), timeout=5)
    assert _connected(await _read(consumers[0]))
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_call_owner_placed_that_someone_else_answers_starts_the_voice_without_him():
    svc, consumers = _group(auto=())
    await svc.start_call(ROOM, requested_by=PEER)  # placed in the group room
    await _quiet_window()
    assert not _connected(await _read(consumers[0]))  # ringing: nobody on it yet
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob answers; Alex never joins
    await async_wait_until(_voice(svc, "on"), timeout=5)
    assert _connected(await _read(consumers[0])) and svc.calls[ROOM].state == "active"
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_peers_who_are_not_eligible_never_start_the_voice_or_keep_it_open():
    from mautrix.types import TrustState
    _, svc, consumers = _review_service(host=_RoomHost(authorized=(PEER,), trust={(BOB, BOB_DEV): TrustState.UNVERIFIED}))
    await svc.start_call(ROOM, requested_by=PEER)
    svc.host.room_members.add(CAROL)
    await svc.on_room_member(_room_member(CAROL, "join"))  # added to the room after Kip's session started
    for user, dev in ((BOB, BOB_DEV), (EVE, EVE_DEV), (CAROL, CAROL_DEV)):
        await svc.on_member_event(_member_evt(user, dev))  # unverified device / not in the room / unverified newcomer
    await _quiet_window()
    assert svc.calls[ROOM].voice == "off" and not _connected(await _read(consumers[0]))
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))  # someone eligible joins
    await async_wait_until(_voice(svc, "on"), timeout=5)
    await svc.on_member_event(_leave(PEER, PEER_DEV))  # and leaves: the others do not keep it open
    await async_wait_until(lambda: not _live(consumers), timeout=5)
    assert svc.calls[ROOM].voice == "off"
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_quick_leave_and_rejoin_settles_on_the_current_presence_with_one_consumer():
    svc, consumers = _group(slow=0.15)  # every SFU token round trip takes a while
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: ROOM in svc.calls and svc.calls[ROOM].voice == "on", timeout=5)
    assert _connected(await _read(consumers[0]))
    await svc.on_member_event(_leave(PEER, PEER_DEV))
    await async_wait_until(_voice(svc, "off"), timeout=5)
    # flaps while a start is still fetching its token: rejoin and leave again back to back
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: len(consumers) == 2, timeout=5)  # the restart is now fetching its token
    await svc.on_member_event(_leave(PEER, PEER_DEV))
    await async_wait_until(lambda: not svc._voice_tasks and not _live(consumers), timeout=5)
    assert svc.calls[ROOM].voice == "off"
    await svc.on_member_event(_member_evt(PEER, PEER_DEV))
    await async_wait_until(lambda: not svc._voice_tasks and svc.calls[ROOM].voice == "on", timeout=5)
    live = _live(consumers)
    assert len(live) == 1 and _connected(await _read(live[0]))
    _end_tasks(svc)
