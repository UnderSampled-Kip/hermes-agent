"""A live member turn is never deferred.

Same-process lease lapse fences the driver's own running attempt as `indeterminate`. The member transport
is NOT `runtime.rpc` (the canonical hosted service's shape), so recovery takes the receipt-capable probe.
Behaviour contract: hold while active, reconcile from the exact receipt, never resubmit.
"""
from __future__ import annotations

import contextlib
import time

import pytest

from gateway import hosted_room_driver as state
from gateway import hosted_rooms
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_driver import HostedRoomBinding, HostedRoomRuntime

ROOM_ID, PROFILE = "room-1", "ops"
BINDING = HostedRoomBinding(room_id=ROOM_ID, gateway_id="gateway-a", authority_epoch=1)
IDENTITY = state.HostedTaskIdentity(room_id=ROOM_ID, task_id="task-1", thread_id="thread-1", turn_id="turn-1")


class _MemberTransport:
    """Per-member canonical-shaped transport: durable receipt history + live info, no submit expected."""

    accepts_attachments = False

    def __init__(self) -> None:
        self.active, self.receipts, self.submits = True, [], 0

    def resolve_exact(self, *, profile, title, source):
        return {"session_id": "member-session", "title": title}

    def resume(self, *, profile, session_id, source):
        return {"session_id": session_id}

    def history(self, *, profile, session_id, source):
        return list(self.receipts)

    def info(self, *, profile, session_id, source):
        return {"active": self.active, "task_id": IDENTITY.task_id if self.active else None}

    def submit(self, **_kwargs):
        self.submits += 1
        raise AssertionError("an attempt that already ran must never be resubmitted")


@pytest.fixture
def db(tmp_path):
    """A store handle on the test home, closed at teardown."""
    store = open_persistence(profile_scope(home=tmp_path))
    hosted_rooms.create_room(
        store, placement="profile", room_id=ROOM_ID, name="Release room", members=[{"profile": PROFILE, "handle": PROFILE}],
        authority_gateway_id=BINDING.gateway_id, now=time.time())
    yield store
    store.close()


def test_live_member_turn_is_not_deferred_and_late_receipt_reconciles(db):
    now, member = [100.0], _MemberTransport()
    runtime = HostedRoomRuntime(
        store=db, placement="profile", rooms=[BINDING], rpc=object(), transport_resolver=lambda _b, _t: member,
        turn_lock=lambda _profile: contextlib.nullcontext(), clock=lambda: now[0],
        lease_ttl_seconds=30, indeterminate_defer_seconds=5)
    # The driver's OWN lease lapses mid-attempt (same process_generation, new lease generation next cycle).
    lease = state.acquire_lease(
        db, placement="profile", room_id=ROOM_ID, gateway_id=BINDING.gateway_id, authority_epoch=BINDING.authority_epoch,
        process_generation=runtime.process_generation, ttl_seconds=1, clock=lambda: now[0])
    state.admit_task(db, IDENTITY, placement="profile", payload={"target_profile": PROFILE, "prompt": "Apply the fix.",
                                            "source_event_seq": 1}, clock=time.time)
    state.start_task(db, IDENTITY, lease, placement="profile", expected_cancel_generation=0, clock=lambda: now[0])

    now[0] = 102.0                       # lease expired; reclaimed as a new generation -> recover_room
    runtime._process_room(BINDING)
    assert state.get_task(db, IDENTITY, placement="profile")["status"] == "indeterminate"

    now[0] = 500.0                       # far beyond indeterminate_defer_seconds, member still working
    runtime._process_room(BINDING)
    assert state.get_task(db, IDENTITY, placement="profile")["status"] == "indeterminate", "live work must not be deferred"
    assert ROOM_ID in runtime.status()["blocked_rooms"]

    member.active = False                # member finishes: exact durable receipt appears in history
    member.receipts = [{"role": "assistant", "task_id": IDENTITY.task_id, "execution_generation": 1,
                        "status": "settled", "message_id": "reply:task-1", "content": "Done."}]
    now[0] = 501.0
    runtime._process_room(BINDING)
    task = state.get_task(db, IDENTITY, placement="profile")
    assert task["status"] == "settled" and task["result"]["text"] == "Done."
    assert member.submits == 0
