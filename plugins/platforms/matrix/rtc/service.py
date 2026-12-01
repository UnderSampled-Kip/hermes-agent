"""MatrixRTC call control owned by the Matrix adapter (the single Matrix identity and crypto owner).

The adapter's own mautrix client does everything Matrix-side: call membership state, ring
notifications, the OpenID token for the SFU authorization service, and Olm-encrypted per-member media
keys. A voice consumer only ever receives the scoped LiveKit join material and media keys (see
:mod:`.consumer`). Calls are bound to one room and one authorized caller; nothing is auto-answered
unless the caller is on the operator's explicit auto-accept list for a DM.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import secrets
import shlex
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Sequence
from urllib.parse import urlparse

from . import protocol as p
from .consumer import ConsumerSession, ConsumerTimeout, launch_subprocess
from .voice_backend import RESUME_LINES, resume_transcript

logger = logging.getLogger(__name__)

RING_TIMEOUT_S = 60.0
# A call the voice itself ended (its ``hang_up`` tool, after the caller's goodbye had played out); Kip's call-end turn
# follows as for any hang-up.
VOICE_HANGUP_REASON = "the voice hung up after the caller said goodbye"
TEXTED_MAX, TEXTED_CHARS = 10, 160  # what a delegation's turn posted to the room, as told to the voice
# How long an inbound auto-join waits for Kip's call-start brief (his turn on the ring) before it answers without one.
BRIEF_TIMEOUT_S = 20.0
# ...and how long in all once a turn has the ring in hand (its processing started, or it was steered into the turn that
# was running), still ringing. 2026-11-26: Kip's answer came 7.9 s after the ring (16:23, cold, with a ToolSearch
# fetch) and 17.5 s after it (12:58, while reading docs; the caller had left at 15 s); a ring steered into a running turn
# also waits for that turn's tool in flight. 30 s covers those with room, and the caller stays in the call meanwhile.
BRIEF_CAP_S = 30.0
# The voice's instructions are Hermes's own session-start assembly for the ``voice`` platform (SOUL, memory, user
# profile and the voice's platform hint: ``agent.system_prompt.build_spoken_system_prompt``); Kip's brief rides as
# startup data. A brief that failed or timed out (or a turn that ended without one) has the voice greet on its own.
UNBRIEFED = frozenset({"turn_failed", "timeout", "turn_without_brief"})
CALLER_LEFT = "caller_left"  # a waiting ring's caller left before Kip answered: nothing is picked up
LATE_BRIEF = ("Your memory of this call has come through now (you picked up before it did). Use it from here on; "
              "don't announce it.")
MAX_MEMORY_CHARS = 6000
MAX_OPENING_CHARS = 1000
JOINED = frozenset({"joining", "calling", "active"})
TRUST_LEVELS = {"verified": 300, "cross_signed_trusted": 200, "cross_signed_tofu": 100}
# A user added to the room after Kip's call session started needs a *verified* device to take part: mautrix
# resolve_trust() >= CROSS_SIGNED_TRUSTED, i.e. the device is signed by its owner's self-signing key and the
# owner's master key is signed by Kip's user-signing key (Kip verified that user), or the device itself is
# locally verified (VERIFIED). Prior room members need the MSC4153 baseline (min_device_trust) only.
NEWCOMER_TRUST = TRUST_LEVELS["cross_signed_trusted"]


class _Aborted(Exception):
    """The call ended while we were joining it."""
ALONE_GRACE_S = 8.0
USE_KEY_DELAY_S = 1.0
MEMBERSHIP_EXPIRES_MS = 60 * 60 * 1000
REFRESH_EVERY_S = 20 * 60
JWT_MIN_TTL_S = 60
HTTP_TIMEOUT_S = 15
JOB_TIMEOUT_S = 20.0  # one queued Matrix event's handling; a stuck homeserver call is abandoned


class CallError(RuntimeError):
    """A call action was refused or failed; the message is safe to show the caller."""


@dataclass
class RTCConfig:
    enabled: bool = False
    auto_accept_users: frozenset[str] = frozenset()
    service_url: str = ""  # operator override of SFU discovery
    consumer_command: tuple[str, ...] = ()
    consumer_cwd: str = ""
    ring_timeout_s: float = RING_TIMEOUT_S
    brief_timeout_s: float = BRIEF_TIMEOUT_S
    brief_cap_s: float = BRIEF_CAP_S
    allow_insecure_loopback: bool = False  # fixtures only: http://127.0.0.1 services
    mode: str = "auto"  # auto (Matrix 2.0 when the homeserver supports sticky events) | matrix_2_0 | compatibility
    # Media keys are exchanged only with devices at least this trusted (mautrix TrustState). Element devices are
    # cross-signed by their user, so "cross_signed_tofu" accepts them once the user's master key was seen.
    min_device_trust: str = "cross_signed_tofu"
    # The voice model's connection (``voice_backend``): provider, model and voice as the gateway started (each call
    # reads ``voice_choice.settings`` fresh); the session is held here and the consumer carries media only. Empty
    # model or voice: the provider's default.
    voice_backend: str = "phonic"
    voice_model: str = ""
    voice: str = ""
    # A plain text up to this long reaches the call's voice whole; longer texts, images and files only as a notification.
    text_inline_chars: int = 400

    @classmethod
    def from_env(cls, extra: Optional[dict] = None) -> "RTCConfig":
        extra = extra or {}

        def get(name: str, key: str, default: Any = "") -> Any:
            return os.environ.get(name, extra.get(key, default))

        enabled = str(get("MATRIX_RTC", "rtc", "")).strip().lower() in {"1", "true", "yes", "on"}
        # Auto-join (see ``_auto_join``) has its own key: older builds read ``rtc_auto_accept_users`` with ring-only,
        # encryption-unchecked semantics, so a rollback to one must not inherit this list.
        users = get("MATRIX_RTC_AUTO_JOIN_USERS", "rtc_auto_join_users", "")
        if get("MATRIX_RTC_AUTO_ACCEPT_USERS", "rtc_auto_accept_users", ""):
            logger.warning("Matrix RTC: rtc_auto_accept_users is ignored by this build; use rtc_auto_join_users "
                           "(and remove the old key so an older build does not auto-answer)")
        if isinstance(users, str):
            users = [u.strip() for u in users.split(",")]
        command = get("MATRIX_RTC_CONSUMER_COMMAND", "rtc_consumer_command", "")
        if isinstance(command, str):
            command = shlex.split(command) if command.strip() else []
        return cls(enabled=enabled, auto_accept_users=frozenset(u for u in users if u),
                   service_url=str(get("MATRIX_RTC_SERVICE_URL", "rtc_service_url", "")).strip(),
                   consumer_command=tuple(command), consumer_cwd=str(get("MATRIX_RTC_CONSUMER_CWD", "rtc_consumer_cwd", "")),
                   ring_timeout_s=float(get("MATRIX_RTC_RING_TIMEOUT", "rtc_ring_timeout", RING_TIMEOUT_S) or RING_TIMEOUT_S),
                   brief_timeout_s=float(get("MATRIX_RTC_BRIEF_TIMEOUT", "rtc_brief_timeout", BRIEF_TIMEOUT_S) or BRIEF_TIMEOUT_S),
                   brief_cap_s=float(get("MATRIX_RTC_BRIEF_CAP", "rtc_brief_cap", BRIEF_CAP_S) or BRIEF_CAP_S),
                   allow_insecure_loopback=str(get("MATRIX_RTC_ALLOW_LOOPBACK_HTTP", "rtc_allow_loopback_http", "")).lower()
                   in {"1", "true", "yes"},
                   mode=str(get("MATRIX_RTC_MODE", "rtc_mode", "auto") or "auto").strip().lower(),
                   min_device_trust=str(get("MATRIX_RTC_MIN_DEVICE_TRUST", "rtc_min_device_trust", "cross_signed_tofu")
                                        or "cross_signed_tofu").strip().lower(),
                   voice_backend=str(get("MATRIX_RTC_VOICE_BACKEND", "rtc_voice_backend", "phonic")
                                     or "phonic").strip().lower(),
                   voice_model=str(get("MATRIX_RTC_VOICE_MODEL", "rtc_voice_model", "") or "").strip(),
                   voice=str(get("MATRIX_RTC_VOICE", "rtc_voice", "") or "").strip(),
                   text_inline_chars=int(get("MATRIX_RTC_TEXT_INLINE_CHARS", "rtc_text_inline_chars", 400) or 400))


@dataclass
class Call:
    room_id: str
    controller: str  # the authorized user who rang, answered or placed it: call control, not who may speak
    direction: str  # "incoming" | "outgoing"
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "ringing"  # ringing | accepting | joining | calling | active | ended
    notification_event: str = ""
    membership_event: str = ""
    created_ts: int = 0
    own_index: int = 0
    own_key: bytes = b""
    remote_keys: dict[str, dict[int, bytes]] = field(default_factory=dict)  # livekit identity -> index -> key
    keyed_devices: set[tuple[str, str]] = field(default_factory=set)
    consumer: Optional[ConsumerSession] = None
    tasks: list[asyncio.Task] = field(default_factory=list)
    ended_reason: str = ""
    jwt_identity: str = ""
    mode: str = p.MATRIX_2_0
    member_id: str = ""
    delay_id: str = ""
    delegations: int = 0
    reply_listeners: int = 0
    published: bool = False  # our membership (or its delayed leave) is on the homeserver
    left: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: dict[str, str] = field(default_factory=dict)  # handed-off request id -> the consumer's delegation id
    prior_members: Optional[set] = None  # the room's joined users when Kip's call session started (None before)
    verified: set = field(default_factory=set)  # (user, device) of later-added members with a verified device
    # The voice (the consumer's LiveKit media and the voice model's session held here) runs only while an eligible
    # participant is on the call, whoever it is (the owner's presence drives auto-join, not the voice); with nobody
    # eligible (ringing, unanswered, everyone left) the consumer idles unconnected and Kip just stays in the call.
    voice: str = "off"  # off | on: whether the current consumer was sent "connect"
    connected: bool = False  # the voice ran at some point: the call holds the room's texts and wakes Kip at its end
    direct: Any = None  # the voice model's session (``voice_backend``), held here once the consumer's offer is answered
    voice_choice: Optional[dict] = None  # the voice this call uses (``voice_choice.settings``), read when it starts
    # Kip's call-start brief: what the voice should know for this call, and a suggested opening. Both are startup
    # data for the voice, which decides itself when and how to open. Explicit only (``matrix_call`` start/answer).
    memory: str = ""
    opening: str = ""
    brief: str = "none"  # kip | timeout | turn_failed | turn_without_brief | none
    # The call's transcript, every voice session's, as (role, text): a caller who drops and comes back to the same call
    # gets a new voice session, which carries on from it (``voice_backend.resume_transcript``) instead of opening again.
    said: list = field(default_factory=list)
    voice_sessions: int = 0  # voice sessions opened for this call
    # A delegation's answer, by request: every user-facing text of its turn, by segment (a voice-routed message, or turn
    # text posted to the room), in order; an edit replaces its segment. The voice gets them all, not just the last.
    answers: dict[str, dict[str, str]] = field(default_factory=dict)
    texted: dict[str, list[str]] = field(default_factory=dict)  # what the delegation's turn posted to the room
    voice_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    own_identity: str = ""
    sfu: Optional[tuple[str, str]] = None  # the join's SFU token, used by the first voice start if still valid
    # When each step of the voice path first happened (``_mark``, monotonic seconds) and how many pcm frames crossed
    # the gateway each way: timing for a slow first answer, never content.
    marks: dict = field(default_factory=dict)
    frames_in: int = 0
    frames_out: int = 0
    # The current voice session's readiness ("session": its sideband started; "media": the consumer connected) and
    # whether the caller has been heard on this call yet: when the prepared opening may be said (``_greet_when_ready``).
    voice_ready: set = field(default_factory=set)
    caller_active: bool = False

    def summary(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "room_id": self.room_id, "peer": self.controller, "state": self.state,
                "direction": self.direction, "mode": self.mode, "remote_participants": sorted(self.remote_keys),
                "consumer_pid": self.consumer.pid if self.consumer else None, "voice": self.voice,
                "ended_reason": self.ended_reason, "brief": self.brief}


ConsumerFactory = Callable[[Call], Awaitable[ConsumerSession]]


class MatrixRTCService:
    """Per-adapter call controller. ``host`` is the MatrixAdapter (duck-typed for tests)."""

    def __init__(self, host: Any, config: RTCConfig, *, consumer_factory: Optional[ConsumerFactory] = None,
                 http: Any = None):
        self.host = host
        self.config = config
        self._consumer_factory = consumer_factory
        self._direct_factory: Optional[Callable[[], Any]] = None  # tests: a fake direct voice session
        self._briefs: dict[str, asyncio.Future] = {}  # room -> the ring waiting for Kip's call-start brief
        self._ring_in_hand: set[str] = set()  # rooms whose waiting ring a turn has taken up (``ring_turn_started``)
        self._ring_callers: dict[str, str] = {}  # room -> whose call the waiting ring is
        self._missed: dict[str, float] = {}  # room -> when the caller of a waiting ring left (monotonic), unanswered
        self._http = http
        self.calls: dict[str, Call] = {}
        self.members: dict[str, dict[tuple[str, str], p.Membership]] = {}
        self._service_url: Optional[str] = None
        self._lock = asyncio.Lock()
        self._closing = False
        self.joined: dict[str, set[str]] = {}  # room -> joined Matrix users (room membership, not call membership)
        self._auto_tasks: set = set()  # pending auto-joins (kept referenced)
        self._voice_tasks: set = set()  # voice start/stop passes (kept referenced; never cancelled mid-launch)
        self._loop: Optional[asyncio.AbstractEventLoop] = None  # the gateway loop this service's state belongs to
        # room -> memberships present when someone hung Kip up: their refreshes must not pull Kip back in
        self._auto_suppressed: dict[str, set[tuple[str, str, str]]] = {}
        self._inboxes: dict[str, asyncio.Queue] = {}
        self._workers: dict[str, asyncio.Task] = {}

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """The loop owning the Matrix client, the HTTP session and the locks (the adapter's)."""
        self._loop = loop

    def _require_owner_loop(self) -> None:
        if self._loop is not None and asyncio.get_running_loop() is not self._loop:
            raise CallError("call control must run on the gateway loop")

    # ── identity helpers ───────────────────────────────────────────────────────────────────────
    @property
    def client(self) -> Any:
        return self.host._client

    @property
    def me(self) -> tuple[str, str]:
        return str(self.client.mxid), str(self.client.device_id)

    def _remote_members(self, room_id: str) -> list[p.Membership]:
        now = int(time.time() * 1000)
        me = self.me
        return [m for k, m in self.members.get(room_id, {}).items() if k != me and m.active(now)]

    def _membership_summary(self, room_id: str) -> str:
        """The room's remote call memberships as Kip sees them now, for the log: who, mode, active or expired, and
        whether they are still joined to the room."""
        now, joined = int(time.time() * 1000), self.joined.get(room_id, set())
        rows = [f"{m.user_id}/{m.device_id} {m.mode} {'active' if m.active(now) else 'expired'}"
                f"{'' if m.user_id in joined else ' not-in-room'}"
                for k, m in self.members.get(room_id, {}).items() if k != self.me]
        return ", ".join(rows) or "none"

    def _participants(self, call: "Call") -> list[p.Membership]:
        """Who Kip hears and speaks to: active MatrixRTC memberships of users currently joined to the call's room
        who were members when Kip's session started, or, if added since, whose device is verified (``_reconcile``
        checks newcomers). A call-membership event alone (or an SFU participant) is never enough; leaving the room
        revokes it. Each member's media key must also arrive Olm-encrypted from that exact device (``on_keys``)."""
        joined = self.joined.get(call.room_id, set())
        prior = joined if call.prior_members is None else call.prior_members
        return [m for m in self._remote_members(call.room_id) if m.user_id in joined
                and (m.user_id in prior or (m.user_id, m.device_id) in call.verified)]

    async def _admit_newcomers(self, call: Call) -> None:
        """Members added to the room during the session: admitted only once their device is verified."""
        if call.prior_members is None:
            return
        joined = self.joined.get(call.room_id, set())
        for m in self._remote_members(call.room_id):
            key = (m.user_id, m.device_id)
            if m.user_id in joined and m.user_id not in call.prior_members and key not in call.verified:
                if await self._device_trusted(m.user_id, m.device_id, minimum=NEWCOMER_TRUST):
                    call.verified.add(key)

    async def _refresh_joined(self, room_id: str) -> set[str]:
        try:
            self.joined[room_id] = set(await self.host._rtc_room_members(room_id))
        except Exception as exc:
            logger.warning("Matrix RTC: could not read the members of %s: %s", room_id, _safe(exc))
        return self.joined.get(room_id, set())

    def _authorized(self, room_id: str, user_id: str) -> bool:
        """The gateway's own (live) authorization of a user in a room."""
        check = getattr(self.host, "_is_authorized_user", None)
        if callable(check):
            return bool(check(user_id, room_id))
        return user_id in (getattr(self.host, "_allowed_user_ids", set()) or set())

    async def _may_control(self, room_id: str, user_id: str) -> bool:
        """Call control (ring handling, accept, hang up, start): a user the gateway authorizes in this room who is
        joined to it. Any room Kip is in qualifies: a DM, a group room or a dedicated Element call room."""
        return self._authorized(room_id, user_id) and user_id in await self._refresh_joined(room_id)

    def dispatch_authorized(self, room_id: str) -> bool:
        """May this room's live call hand spoken requests to the room's text session? The speaker is not
        identified, so the room's normal authorization must hold for every eligible participant who could have
        spoken. Re-checked by the adapter on native admission (``reauthorize_native_roles``)."""
        call = self.calls.get(room_id)
        if call is None or call.state not in {"calling", "active"}:
            return False
        users = {m.user_id for m in self._participants(call)}
        return bool(users) and all(self._authorized(room_id, u) for u in users)

    # ── event intake: the sync loop only enqueues; one worker per room applies its events in order ─
    def enqueue(self, handler: Callable[[Any], Awaitable[None]], evt: Any) -> None:
        """Called from the Matrix sync dispatcher: never awaits network or consumer I/O. Rooms are independent,
        so a slow homeserver call in one room never delays another call's leave, key or ring handling."""
        room = str(getattr(evt, "room_id", "") or _content_dict(evt).get("room_id") or "")  # to-device: in content
        inbox = self._inboxes.setdefault(room, asyncio.Queue())
        worker = self._workers.get(room)
        if worker is None or worker.done():
            self._workers[room] = asyncio.ensure_future(self._drain_inbox(inbox))
        inbox.put_nowait((handler, evt))

    async def idle(self) -> None:
        for inbox in list(self._inboxes.values()):
            await inbox.join()

    async def _drain_inbox(self, inbox: asyncio.Queue) -> None:
        while True:
            handler, evt = await inbox.get()
            try:
                await asyncio.wait_for(handler(evt), JOB_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning("Matrix RTC: event handling exceeded %.0f s; abandoned", JOB_TIMEOUT_S)
            except Exception as exc:
                logger.warning("Matrix RTC: event handling failed: %s", _safe(exc))
            finally:
                inbox.task_done()

    # ── inbound Matrix events (registered on the adapter's client) ─────────────────────────────
    async def on_member_event(self, evt: Any) -> None:
        """Compatibility-mode membership: a ``org.matrix.msc3401.call.member`` state event."""
        room_id, sender, state_key = str(evt.room_id), str(evt.sender), str(evt.state_key or "")
        parsed = p.parse_membership(room_id, sender, state_key, _content_dict(evt), str(getattr(evt, "event_id", "") or ""),
                                    int(getattr(evt, "timestamp", 0) or 0))
        await self._membership_changed(room_id, sender, parsed, lambda m: m.mode == p.COMPATIBILITY and m.state_key == state_key)

    async def on_rtc_member_event(self, evt: Any) -> None:
        """Matrix 2.0 membership: a sticky ``org.matrix.msc4143.rtc.member`` event (decrypted if the room is)."""
        room_id, sender = str(evt.room_id), str(evt.sender)
        parsed, member_id = p.parse_rtc_membership(room_id, sender, _content_dict(evt), str(getattr(evt, "event_id", "") or ""),
                                                   int(getattr(evt, "timestamp", 0) or 0))
        if parsed is not None and not parsed.active():
            return  # a sticky event replayed after its lifetime
        await self._membership_changed(room_id, sender, parsed, lambda m: m.mode == p.MATRIX_2_0 and m.member_id == member_id)

    async def _membership_changed(self, room_id: str, sender: str, parsed: Optional[p.Membership],
                                  matches_leave: Callable[[p.Membership], bool]) -> None:
        room = self.members.setdefault(room_id, {})
        key, gone = None, []
        if parsed is not None:
            key = (parsed.user_id, parsed.device_id)
            previous = room.get(key)
            if previous is not None and previous.livekit_identity != parsed.livekit_identity:
                gone.append(previous)  # same device re-joined under a new member id
            room[key] = parsed
        else:  # leave: drop the membership this event retracts
            for k, m in list(room.items()):
                if m.user_id == sender and matches_leave(m):
                    key = k
                    gone.append(room.pop(k))
        if key is None or key == self.me:
            return
        for member in gone:  # every call-membership change is logged: it decides who the voice may serve
            logger.info("Matrix RTC: call membership of %s/%s in %s ended (%s)", member.user_id, member.device_id,
                        room_id, "re-joined under a new member id" if parsed is not None else "left")
        if parsed is not None:
            logger.info("Matrix RTC: call membership of %s/%s in %s (%s, %s)", parsed.user_id, parsed.device_id,
                        room_id, parsed.mode, "active" if parsed.active() else "expired")
        for member in gone:
            self._auto_suppressed.get(room_id, set()).discard((member.user_id, member.device_id, member.livekit_identity))
        if gone and parsed is None:
            self._caller_left_ring(room_id)
        if parsed is not None and parsed.active() and parsed.user_id in self.config.auto_accept_users:
            self._schedule_auto_join(room_id, parsed)
        call = self.calls.get(room_id)
        if call is None or call.state == "ended":
            return
        for member in gone:
            call.remote_keys.pop(member.livekit_identity, None)
        if call.state in JOINED:
            await self._reconcile(call)
        elif call.state == "ringing" and not any(m.user_id == call.controller for m in self._participants(call)):
            await self._end(call, "caller left before answer")

    async def on_room_member(self, evt: Any) -> None:
        """``m.room.member``: room membership bounds call participation. A leave, kick or ban revokes a user's call
        presence at once (their call-membership event may never be retracted); a late join admits it."""
        room_id, user = str(evt.room_id), str(getattr(evt, "state_key", "") or "")
        membership = str(_content_dict(evt).get("membership") or "")
        if not user or user == self.me[0]:
            return
        joined = self.joined.setdefault(room_id, set())
        if membership == "join":
            joined.add(user)
        else:
            joined.discard(user)
        call = self.calls.get(room_id)
        if call is None or call.state == "ended":
            return
        if membership != "join" and call.prior_members is not None:
            call.prior_members.discard(user)  # re-added later, they are a newcomer for this session
            call.verified = {d for d in call.verified if d[0] != user}
        if membership != "join" and user == call.controller and call.state in {"ringing", "accepting"}:
            await self._end(call, "the caller left the room")
            return
        if call.state in JOINED:
            await self._reconcile(call)

    async def _reconcile(self, call: Call) -> None:
        """Bring keys and the consumer's hearing list in line with the current participants."""
        await self._admit_newcomers(call)
        participants = self._participants(call)
        current = {(m.user_id, m.device_id) for m in participants}
        identities = {m.livekit_identity for m in participants}
        removed = {d for d in call.keyed_devices if d not in current}
        for identity in [i for i in call.remote_keys if i not in identities]:
            call.remote_keys.pop(identity, None)
        call.keyed_devices -= removed
        if call.state == "joining":
            return  # the join shares keys and the hearing list once the consumer is connected
        for member in participants:
            if (member.user_id, member.device_id) not in call.keyed_devices:
                await self._send_key_to(call, member)
        if participants and call.state == "calling":
            call.state = "active"
        self._kick_voice(call)
        await self._push_members(call)
        if removed and participants:
            await self._rotate_own_key(call)  # whoever left cannot decrypt what Kip says next
        elif not participants and not self._still_ringing_out(call):
            self._spawn(call, self._hangup_if_alone(call))

    async def on_notification(self, evt: Any) -> None:
        room_id, sender = str(evt.room_id), str(evt.sender)
        content = _content_dict(evt)
        if sender == self.me[0] or content.get("slot_id", p.SLOT_ID) != p.SLOT_ID or not p.notification_live(content):
            return
        if not await self._may_control(room_id, sender):
            # Anyone in the room may take part once Kip is in the call; only authorized users make Kip ring.
            logger.info("Matrix RTC: not ringing for %s in %s (not authorized for call control)", sender, room_id)
            return
        async with self._lock:
            existing = self.calls.get(room_id)
            if existing is not None and existing.state != "ended":
                logger.info("Matrix RTC: ring from %s in %s for call %s, already %s", sender, room_id, existing.call_id,
                            existing.state)
                return
            call = Call(room_id=room_id, controller=sender, direction="incoming",
                        notification_event=str(getattr(evt, "event_id", "") or ""))
            self.calls[room_id] = call
        logger.info("Matrix RTC: incoming call %s from %s in %s", call.call_id, sender, room_id)
        self._spawn(call, self._ring_timeout(call))
        if sender in self.config.auto_accept_users:
            self._spawn(call, self._auto_join(room_id, sender, rung=True))
        else:
            await self._notice(room_id, "📞 Incoming call. Reply `!call accept` to answer or `!call hangup` to decline.")

    def _schedule_auto_join(self, room_id: str, member: p.Membership) -> None:
        if (member.user_id, member.device_id, member.livekit_identity) in self._auto_suppressed.get(room_id, set()):
            return
        task = asyncio.ensure_future(self._auto_join(room_id, member.user_id))
        self._auto_tasks.add(task)
        task.add_done_callback(self._auto_tasks.discard)
        task.add_done_callback(_log_task_error)

    async def _auto_gate(self, room_id: str, user_id: str) -> str:
        """Why ``user_id``'s call presence may not bring Kip in ("" when it may)."""
        if not await self._may_control(room_id, user_id) or self.me[0] not in self.joined.get(room_id, set()):
            return "not authorized"
        allowed = getattr(self.host, "_is_allowed_matrix_room_event", None)
        if callable(allowed) and not await allowed(room_id):
            return "room not allowed"
        encrypted = getattr(self.host, "_rtc_room_encrypted", None)
        if not callable(encrypted) or not await encrypted(room_id):
            return "room not encrypted"
        mine = [m for m in self._remote_members(room_id) if m.user_id == user_id]
        if not mine:
            return "not in the call"
        if not all([await self._device_trusted(m.user_id, m.device_id) for m in mine]):
            return "unverified device"
        return ""

    async def _auto_join(self, room_id: str, user_id: str, *, rung: bool = False) -> None:
        """"If I'm in the call, then you join": an auto-join user's authenticated presence in a call in a room
        Kip is in and allowed to use brings Kip in (no ring or typed accept needed). One join per call."""
        existing = self.calls.get(room_id)
        if (existing is not None and existing.state not in {"ringing", "ended"}) or room_id in self._briefs:
            return  # joined, or already waiting for Kip's brief to join
        why = await self._auto_gate(room_id, user_id)
        if why:
            logger.info("Matrix RTC: not auto-joining %s for %s: %s", room_id, user_id, why)
            if rung:
                await self._notice(room_id, "📞 Incoming call from an unverified device. Reply `!call accept` to answer."
                                   if why == "unverified device" else
                                   "📞 Incoming call. Reply `!call accept` to answer or `!call hangup` to decline.")
            return
        if not rung:  # the caller's call membership came before (or without) a ring notification
            logger.info("Matrix RTC: %s is in a call in %s; answering it", user_id, room_id)
        briefed = await self._ring_brief(room_id, user_id)
        if briefed is None:
            return
        memory, opening, brief = briefed
        try:
            await self.accept(room_id, requested_by=user_id, memory=memory, opening=opening, brief=brief)
        except CallError as exc:
            logger.info("Matrix RTC: auto-join of %s not needed or failed: %s", room_id, exc)

    async def _ring_brief(self, room_id: str, user_id: str) -> Optional[tuple[str, str, str]]:
        """Before answering (a ring, or the caller's call membership): the call wakes the room's session for one turn,
        in which Kip supplies the call-start brief (``matrix_call`` answer: memory and opening). Answers without one
        when that turn fails, ends without it, or outlasts ``brief_timeout_s``; the outcome is the call's structured
        ``brief`` status. None when another join of this call is already waiting for the brief."""
        if room_id in self._briefs:
            return None
        wake = getattr(self.host, "_rtc_ring_wake", None)
        if wake is None or self.config.brief_timeout_s <= 0:
            return "", "", "none"
        waiting = self._briefs[room_id] = asyncio.get_running_loop().create_future()
        self._ring_in_hand.discard(room_id)
        self._ring_callers[room_id] = user_id
        self._missed.pop(room_id, None)
        started = asyncio.get_running_loop().time()
        try:
            await wake(room_id, user_id)
            try:
                memory, opening, brief = await asyncio.wait_for(asyncio.shield(waiting), self.config.brief_timeout_s)
            except asyncio.TimeoutError:
                more = self.config.brief_cap_s - (asyncio.get_running_loop().time() - started)
                if room_id not in self._ring_in_hand or more <= 0:
                    raise
                logger.info("Matrix RTC: Kip's turn has the ring in %s; ringing up to %.0f s more", room_id, more)
                memory, opening, brief = await asyncio.wait_for(asyncio.shield(waiting), more)
        except asyncio.TimeoutError:
            memory, opening, brief = "", "", "timeout"
        except Exception as exc:
            logger.warning("Matrix RTC: the ring did not reach the room's session: %s", _safe(exc))
            memory, opening, brief = "", "", "turn_failed"
        finally:
            self._briefs.pop(room_id, None)
            self._ring_in_hand.discard(room_id)
            self._ring_callers.pop(room_id, None)
        if brief == CALLER_LEFT:
            logger.info("Matrix RTC: not answering %s: the caller left before Kip answered", room_id)
            return None
        logger.info("Matrix RTC: answering %s with brief status %s", room_id, brief)
        return memory, opening, brief

    def _caller_left_ring(self, room_id: str) -> None:
        """The caller of a ring still waiting for Kip's brief has no call membership left: the wait and the pickup are
        cancelled, and Kip's later answer is told why (2026-11-26 18:14:54: the caller left 0.8 s after joining; the
        gateway went on waiting, and Kip's answer at 18:15:05 reported "answering")."""
        waiting = self._briefs.get(room_id)
        caller = self._ring_callers.get(room_id)
        if waiting is None or waiting.done() or not caller:
            return
        if any(m.user_id == caller and m.active() for m in self.members.get(room_id, {}).values()):
            return  # another of their devices is still in the call
        self._missed[room_id] = time.monotonic()
        waiting.set_result(("", "", CALLER_LEFT))

    def answer_refusal(self, room_id: str) -> str:
        """Why ``matrix_call answer`` found nothing to answer in ``room_id``, for Kip (never a pickup claim)."""
        left = self._missed.get(room_id)
        if left is not None:
            return (f"The caller left {max(0, round(time.monotonic() - left))} s ago, before you answered; the call was "
                    "not picked up.")
        return "No call is ringing for you to answer in this room."

    def ring_waiting(self, room_id: str) -> bool:
        """A ring in ``room_id`` is waiting for Kip's brief (it has not been answered yet)."""
        waiting = self._briefs.get(room_id)
        return waiting is not None and not waiting.done()

    def brief_answer(self, room_id: str, memory: str, opening: str) -> bool:
        """Kip's brief for the ring his turn is about (``matrix_call`` answer); False when no ring waits for one."""
        waiting = self._briefs.get(room_id)
        if waiting is None or waiting.done():
            return False
        waiting.set_result((str(memory or "")[:MAX_MEMORY_CHARS], str(opening or "")[:MAX_OPENING_CHARS], "kip"))
        return True

    def late_brief(self, room_id: str, memory: str, opening: str) -> bool:
        """Kip's brief for a call that was already answered without it (``matrix_call`` answer after the pickup): the
        voice gets it as silent context, to use from now on. False when there is no such call."""
        from .voice_backend import startup_text
        call = self.calls.get(room_id)
        if call is None or call.state != "active" or call.brief not in UNBRIEFED or call.direct is None:
            return False
        text = startup_text(str(memory or "")[:MAX_MEMORY_CHARS], str(opening or "")[:MAX_OPENING_CHARS])
        if not text:
            return False
        call.brief = "kip_late"
        call.memory = str(memory or "")[:MAX_MEMORY_CHARS]  # a later voice session of this call keeps it
        self._spawn(call, call.direct.thinking(f"{LATE_BRIEF}\n\n{text}"))
        return True

    def ring_turn_started(self, room_id: str) -> None:
        """A turn has the ring in hand (its own, or the running turn it was steered into): the pickup waits for its
        brief up to ``brief_cap_s`` instead of ``brief_timeout_s``."""
        if room_id in self._briefs:
            self._ring_in_hand.add(room_id)

    def ring_turn_done(self, room_id: str, ok: bool) -> None:
        """The ring's turn ended: without a brief it answers now, never waiting out the timeout."""
        waiting = self._briefs.get(room_id)
        if waiting is not None and not waiting.done():
            waiting.set_result(("", "", "turn_without_brief" if ok else "turn_failed"))

    async def on_decline(self, evt: Any) -> None:
        call = self.calls.get(str(evt.room_id))
        content = _content_dict(evt)
        rel = content.get("m.relates_to") if isinstance(content.get("m.relates_to"), dict) else {}
        if (call and call.direction == "outgoing" and call.state == "calling" and str(evt.sender) == call.controller
                and rel.get("event_id") == call.notification_event):
            await self._end(call, "declined")

    async def on_keys(self, evt: Any) -> None:
        """A decrypted ``io.element.call.encryption_keys`` to-device event."""
        sender = str(evt.sender)
        key = p.parse_keys(sender, _content_dict(evt))
        if key is None:
            return
        call = self.calls.get(key.room_id)
        if call is None or call.state not in JOINED:
            return
        if sender not in self.joined.get(key.room_id, set()):
            logger.warning("Matrix RTC: dropping media key from %s: not joined to the call's room", sender)
            return
        member = self.members.get(key.room_id, {}).get((sender, key.device_id))
        if member is None or not member.active():
            logger.warning("Matrix RTC: dropping media key from %s/%s: not a call member", sender, key.device_id)
            return
        if member.mode == p.MATRIX_2_0 and key.member_id != member.member_id:
            logger.warning("Matrix RTC: dropping media key for a stale membership of %s/%s", sender, key.device_id)
            return
        sender_key = getattr(evt, "sender_key", None)
        crypto = getattr(self.client, "crypto", None)
        device = None
        if crypto is not None and sender_key:
            with contextlib.suppress(Exception):
                device = await crypto.get_or_fetch_device_by_key(sender, sender_key)
        if device is None or str(device.device_id) != key.device_id:
            logger.warning("Matrix RTC: dropping media key: Olm sender device does not match claimed %s/%s",
                           sender, key.device_id)
            return
        if not await self._device_trusted(sender, key.device_id, device):
            logger.warning("Matrix RTC: dropping media key from untrusted device %s/%s", sender, key.device_id)
            return
        await self._admit_newcomers(call)
        if (sender, key.device_id) not in {(m.user_id, m.device_id) for m in self._participants(call)}:
            logger.warning("Matrix RTC: dropping media key from %s/%s: added to the room during this session without a "
                           "verified device", sender, key.device_id)
            return
        identity = member.livekit_identity
        call.remote_keys.setdefault(identity, {})[key.index] = key.key
        if call.consumer and call.voice == "on":
            await self._send_consumer(call, {"type": "key", "identity": identity, "index": key.index, "key": _b64(key.key)})

    # ── actions ────────────────────────────────────────────────────────────────────────────────
    async def start_call(self, room_id: str, *, requested_by: str, memory: str = "", opening: str = "") -> dict[str, Any]:
        """Place a call in ``room_id`` for the authorized ``requested_by`` (ring them, then join), with Kip's brief: the
        voice's memory for this call and the opening it says when they pick up."""
        self._require_owner_loop()
        if not await self._may_control(room_id, requested_by):
            raise CallError("calls are only placed for users authorized in this room")
        async with self._lock:
            existing = self.calls.get(room_id)
            if existing is not None and existing.state != "ended":
                raise CallError(f"a call is already {existing.state} in this room")
            call = Call(room_id=room_id, controller=requested_by, direction="outgoing", state="accepting",
                        memory=str(memory or "")[:MAX_MEMORY_CHARS], opening=str(opening or "")[:MAX_OPENING_CHARS])
            call.brief = "kip" if (call.memory or call.opening) else "none"
            self.calls[room_id] = call
        try:
            await self._join(call)
            call.notification_event = await self._send_event(
                room_id, p.NOTIFICATION_EVENT, p.notification_content(call.membership_event, user_ids=(requested_by,)))
        except _Aborted:
            raise CallError("the call ended while it was being placed") from None
        except Exception as exc:
            await self._end(call, f"start failed: {_safe(exc)}")
            raise CallError(f"could not start the call: {_safe(exc)}") from None
        self._spawn(call, self._ring_timeout(call))
        return call.summary()

    async def accept(self, room_id: str, *, requested_by: str, memory: str = "", opening: str = "",
                     brief: str = "") -> dict[str, Any]:
        """Answer a ringing call, or join a call already running in the room (e.g. a dedicated call room), with Kip's
        brief when he wrote one (``brief``: its status; derived from memory/opening when not given)."""
        self._require_owner_loop()
        if requested_by != self.me[0] and not await self._may_control(room_id, requested_by):
            raise CallError("only a user authorized in this room can bring Kip into its call")
        async with self._lock:
            call = self.calls.get(room_id)
            if (call is None or call.state == "ended") and self._participants(Call(room_id=room_id, controller="",
                                                                                     direction="incoming")):
                call = self.calls[room_id] = Call(room_id=room_id, controller=requested_by, direction="incoming")
        if call is None:
            raise CallError("there is no ringing call in this room")
        async with call.lock:  # one transition at a time: a second accept sees "accepting"
            if call.state != "ringing":
                raise CallError("there is no ringing call in this room")
            call.controller = requested_by if requested_by != self.me[0] else call.controller
            call.state = "accepting"
            call.memory, call.opening = str(memory or "")[:MAX_MEMORY_CHARS], str(opening or "")[:MAX_OPENING_CHARS]
            call.brief = brief or ("kip" if (call.memory or call.opening) else "none")
        try:
            await self._join(call)
        except _Aborted:
            raise CallError("the call ended while it was being answered") from None
        except Exception as exc:
            await self._end(call, f"accept failed: {_safe(exc)}")
            raise CallError(f"could not join the call: {_safe(exc)}") from None
        return call.summary()

    async def hangup(self, room_id: str, *, requested_by: str, reason: str = "hung up") -> dict[str, Any]:
        self._require_owner_loop()
        call = self.calls.get(room_id)
        if call is None or call.state == "ended":
            raise CallError("there is no call in this room")
        if requested_by != self.me[0] and not await self._may_control(room_id, requested_by):
            raise CallError("only a user authorized in this room can end Kip's call")
        # A hangup is a decision: the memberships present now must not auto-join Kip again when they refresh.
        self._auto_suppressed[room_id] = {(m.user_id, m.device_id, m.livekit_identity)
                                          for m in self._remote_members(room_id) if m.user_id in self.config.auto_accept_users}
        await self._end(call, reason)  # never waits for a join in progress: the join notices and unwinds
        return call.summary()

    def status(self, room_id: str) -> Optional[dict[str, Any]]:
        call = self.calls.get(room_id)
        return call.summary() if call else None

    async def close(self) -> None:
        self._closing = True
        for call in list(self.calls.values()):
            if call.state != "ended":
                await self._end(call, "gateway shutting down")
        if self._http is not None and getattr(self, "_owns_http", False):
            await self._http.close()
        for worker in self._workers.values():
            worker.cancel()

    async def cleanup_stale_memberships(self) -> None:
        """After a (re)connect: leave any call membership this device still advertises without a live call."""
        me = self.me
        for room_id, room in list(self.members.items()):
            mine = room.get(me)
            call = self.calls.get(room_id)
            if mine is not None and (call is None or call.state == "ended"):
                with contextlib.suppress(Exception):
                    if mine.mode == p.MATRIX_2_0:
                        await self._send_rtc_member(room_id, p.rtc_leave_content(mine.member_id))
                    else:
                        await self._send_state(room_id, {}, mine.state_key)
                    logger.info("Matrix RTC: left stale call membership in %s", room_id)
                room.pop(me, None)

    # ── voice ↔ Hermes bridge ──────────────────────────────────────────────────────────────────
    def _pending_call(self, request_id: str) -> Optional[Call]:
        """The live call still waiting for the handed-off request ``request_id``. Correlation is by request, never
        by room: nothing else the DM says (other conversation, approval cards, background notices) and nothing
        after the call ended or the request finished can reach the call's audio."""
        for call in self.calls.values():
            if request_id in call.pending and call.state in {"calling", "active"} and call.voice == "on":
                return call
        return None

    def holding(self, room_id: str) -> bool:
        """Whether the room is in call mode: a connected call is live in it, so its texts are held (no turn, no read
        receipt) and previewed to the voice; they reach the room's session when read, or at hang-up."""
        call = self.calls.get(room_id)
        return bool(call is not None and call.connected and call.state in {"calling", "active"})

    def note_held_message(self, room_id: str, item: dict) -> None:
        """A message that arrived in the call's room wakes the voice at the next gap (``notify``), like a smartwatch: a
        short plain text whole, which makes it read (receipt; Kip's session gets it) when the voice can be woken by it
        (``NOTIFY_WAKES``); anything else as a notification only, which leaves it unread until the voice hands it to
        Kip (``dig_in`` opens it) or the hang-up."""
        call = self.calls.get(room_id)
        if call is None or call.voice != "on" or call.state not in {"calling", "active"} or call.direct is None:
            return
        self._spawn(call, self._give_text(call, call.direct, item))

    async def _give_text(self, call: Call, direct: Any, item: dict) -> None:
        from .call_room import text_content
        content = text_content(item)
        try:
            await direct.notify(content)
        except Exception as exc:
            logger.warning("Matrix RTC: text not given to the voice: %s", _safe(exc))
            return
        if not getattr(direct, "NOTIFY_WAKES", True):
            # The voice has it as context but nothing makes it respond: not read, so it stays Kip's (the next
            # hand-over opens it for him, else the hang-up returns it).
            return
        delivered = getattr(self.host, "_rtc_text_delivered", None)
        if delivered is not None and item.get("kind") == "text":
            await delivered(call.room_id, str(item.get("id") or ""), call.call_id, content)

    def note_reply(self, request_id: str, text: str, segment: str = "") -> bool:
        """The handed-off request's turn sent (or edited) user-facing text: one segment of the answer the voice will
        get, in order (an edit replaces its segment). True when the request is pending on a live call, False when
        there is no such call. 2026-11-26 15:01: only the turn's last text (a one-line closer) reached the voice; the
        facts it had written before a tool call did not."""
        call = self._pending_call(request_id)
        if call and text and call.direct is not None:  # each also goes in now as quiet, delegation-scoped progress
            segments = call.answers.setdefault(request_id, {})
            segments[segment or "answer"] = text[:16000]
            self._spawn(call, self._quiet(call.direct, text[:4000], call.pending[request_id]))
        return call is not None

    def note_texted(self, request_id: str, summary: str) -> bool:
        """The handed-off request's turn posted something to the room (a text, a file): the voice is told, as a
        structured item of the result, so it can say so out loud (the caller may not be looking at the chat)."""
        call = self._pending_call(request_id)
        if call and summary.strip():
            items = call.texted.setdefault(request_id, [])
            if len(items) < TEXTED_MAX:
                items.append(summary.strip()[:TEXTED_CHARS])
        return call is not None

    def note_turn_complete(self, request_id: str, ok: bool) -> None:
        """The handed-off request's turn finished: its last reply is the answer the voice should speak."""
        call = self._pending_call(request_id)
        if call:
            delegation = call.pending.pop(request_id)
            segments = call.answers.pop(request_id, {})
            answer = "\n\n".join(text.strip() for text in segments.values() if text.strip())
            texted = call.texted.pop(request_id, [])
            if call.direct is not None:
                self._spawn(call, self._direct_result(call, delegation, answer, ok, texted=texted))

    @staticmethod
    async def _quiet(direct: Any, text: str, delegation_id: Optional[str] = None) -> None:
        """Quiet context for the voice; a backend without a native field for it simply has none."""
        from .voice_backend import Unsupported
        with contextlib.suppress(Unsupported):
            await direct.thinking(text, delegation_id=delegation_id)

    @staticmethod
    def _mark(call: Call, step: str, detail: str = "") -> None:
        """Log the first time ``step`` happens in this call, in seconds since its first marked step (the consumer
        process up). Once per step and call, names and counts only."""
        if step in call.marks:
            return
        now = call.marks[step] = time.monotonic()
        logger.info("Matrix RTC: call %s %s at +%.2fs%s", call.call_id, step, now - min(call.marks.values()),
                    f" ({detail})" if detail else "")

    async def _direct_result(self, call: Call, delegation_id: str, answer: str, ok: bool, error: str = "",
                             texted: Optional[list[str]] = None) -> None:
        """A delegation's result: Kip's answer as commentary (voiced in the model's own words), or a structured status
        when the turn produced none. When the turn posted anything to the room it is structured:
        ``{"answer": ..., "texted_the_caller": [first line of each, ...]}``, so the voice tells the caller."""
        self._mark(call, "result_first", "answered" if answer else ("completed" if ok else "failed"))
        if texted:
            result = json.dumps({"answer": answer or None, "texted_the_caller": list(texted),
                                 **({} if answer or ok else {"status": "failed", "error": error or "turn_failed"})},
                                ensure_ascii=False)
            await call.direct.commentary(delegation_id, result)
            return
        result = answer or json.dumps({"status": "completed_without_answer"} if ok else
                                      {"status": "failed", "error": error or "turn_failed"})
        await call.direct.commentary(delegation_id, result)

    async def _consume(self, call: Call, consumer: ConsumerSession) -> None:
        async for message in consumer.messages():
            if consumer is not call.consumer or call.state == "ended":
                return
            kind = message.get("type")
            if kind == "audio" and call.direct is not None and isinstance(message.get("pcm"), str):
                call.frames_in += 1
                self._mark(call, "caller_audio_first")
                with contextlib.suppress(ValueError):
                    await call.direct.send_audio(base64.b64decode(message["pcm"]))
            elif kind == "offer":
                self._mark(call, "consumer_offer", "sdp" if message.get("sdp") else "pcm")
                await self._direct_open(call, consumer, str(message.get("sdp") or ""))
            elif kind == "hangup":
                await self._end(call, str(message.get("reason") or "consumer ended the call")[:200])
                return
            elif kind == "error":
                logger.warning("Matrix RTC: consumer error: %s", str(message.get("message"))[:300])
            elif kind in {"ready", "connected"}:
                logger.info("Matrix RTC: consumer %s for call %s", kind, call.call_id)
                self._mark(call, f"consumer_{kind}")
                if kind == "connected":
                    call.voice_ready.add("media")
                    await self._greet_when_ready(call, call.direct)
        if call.state != "ended" and consumer is call.consumer:
            await self._end(call, "consumer exited")

    async def _direct_open(self, call: Call, consumer: ConsumerSession, offer_sdp: str) -> None:
        """Open the voice model's session (``voice_backend``) for the consumer's offer (an SDP offer for a webrtc
        backend, none for a pcm one), with Kip's brief as its startup data; answer the consumer, and run the session's
        events here: delegations become the room session's turns, transcripts its rows, pcm audio the consumer's."""
        if call.voice_choice is None and self._direct_factory is None:
            call.voice_choice = await self._voice_choice(call)
        scope = getattr(self.host, "_rtc_profile_scope", None)
        async with (scope(call.room_id) if scope is not None else contextlib.nullcontext()):
            # In the room's profile scope: an incoming call reaches here from the sync loop, with no turn's scope.
            try:
                direct = self._direct_factory() if self._direct_factory is not None else self._voice_backend(call)
            except Exception as exc:
                logger.warning("Matrix RTC: no voice backend %r: %s", (call.voice_choice or {}).get("provider"), _safe(exc))
                await self._send_consumer(call, {"type": "answer", "error": "voice session not opened"})
                return
            try:
                # A later session of the same call (the caller dropped and came back): the call so far, not the opening
                # (2026-11-26 19:14:40: a fresh session replayed Kip's opening word for word, with none of the call).
                resume = resume_transcript(call.said) if call.voice_sessions else None
                answer = await direct.open(self._voice_instructions(call), memory=call.memory, opening=call.opening,
                                           welcome=call.brief in UNBRIEFED,
                                           offer_sdp=offer_sdp, resume=resume)
            except Exception as exc:
                logger.warning("Matrix RTC: voice session for %s not opened: %s", call.call_id, _safe(exc))
                with contextlib.suppress(Exception):
                    await direct.close()
                await self._send_consumer(call, {"type": "answer", "error": "voice session not opened"})
                return
        if consumer is not call.consumer or call.state not in {"calling", "active"}:
            await direct.close()
            return
        call.voice_sessions += 1
        if resume is not None:
            logger.info("Matrix RTC: voice resumed for call %s (session %d, %d lines of the call so far)", call.call_id,
                        call.voice_sessions, resume.count("\n") + 1 if resume else 0)
        call.direct, call.voice_ready = direct, set()
        self._mark(call, "voice_open", f"memory={'yes' if call.memory else 'no'} opening={'yes' if call.opening else 'no'} "
                                       f"brief={call.brief}")
        await self._send_consumer(call, {"type": "answer", "sdp": answer})
        self._spawn(call, self._direct_events(call, direct))

    async def _greet_when_ready(self, call: Call, direct: Any) -> None:
        """The fresh call's prepared opening (``greet``, the GPT-Live direct backend's), said once that voice session's
        sideband has started and the consumer's media is connected, while the call is live on that same session. Not
        when the caller was already heard or a request is being handed off: the opening is dropped, never queued."""
        if (direct is None or call.direct is not direct or call.state not in {"calling", "active"}
                or not getattr(direct, "opening_cue", "") or call.voice_ready != {"session", "media"}):
            return
        if call.caller_active or call.pending:
            direct.opening_cue = ""
            self._mark(call, "opening_skipped", "caller_heard" if call.caller_active else "handoff")
            return
        try:
            if await direct.greet():
                self._mark(call, "opening_cue")
        except Exception as exc:
            logger.warning("Matrix RTC: opening cue for call %s not sent: %s", call.call_id, _safe(exc))

    async def _voice_choice(self, call: Call) -> dict:
        """The voice this call uses: the room session's ``/voice-model`` choice, else config (``voice_choice``), read
        in the room's profile scope (its config.yaml)."""
        from .voice_choice import settings
        session_key = getattr(self.host, "_rtc_session_key", None)
        scope = getattr(self.host, "_rtc_profile_scope", None)
        async with (scope(call.room_id) if scope is not None else contextlib.nullcontext()):
            key = await session_key(call.room_id) if session_key is not None else ""
            return settings(self.config, session_key=key)

    def _voice_backend(self, call: Call) -> Any:
        from . import voice_backend
        now = call.voice_choice or {}
        return voice_backend.create(now["provider"], model=now["model"], voice=now["voice"], speed=now.get("speed"),
                                    extra=now.get("extra_session"))

    def _voice_media(self, call: Call) -> str:
        if self._direct_factory is not None:
            return str(getattr(self._direct_factory, "MEDIA", "webrtc"))
        from . import voice_backend
        try:
            return voice_backend.media((call.voice_choice or {}).get("provider", ""))
        except KeyError:  # an unknown provider: the voice session refuses to open, and the call says so
            return "webrtc"

    async def _direct_events(self, call: Call, direct: Any) -> None:
        heard, reason = 0, ""
        try:
            async for event in direct.events():
                if call.direct is not direct or call.state == "ended":
                    return
                if event["type"] == "started":
                    call.voice_ready.add("session")
                    await self._greet_when_ready(call, direct)
                elif event["type"] == "caller_activity":
                    call.caller_active = True
                elif event["type"] == "delegation":  # the room's session takes its turn (on the caller's latest words)
                    call.caller_active = True
                    self._mark(call, "handoff_first")
                    await self._handoff(call, (event.get("text") or "")[:4000], event["id"][:200],
                                        quick=bool(event.get("quick")), spoken=bool(event.get("spoken")))
                elif event["type"] == "transcript":
                    if event.get("role") == "user":
                        call.caller_active = True
                    if event.get("role") == "assistant" and str(event.get("text") or "").strip():
                        self._mark(call, "voice_said_first")
                    if str(event.get("text") or "").strip():
                        call.said.append((event.get("role"), str(event["text"])[:2000]))
                        del call.said[:-RESUME_LINES]
                    if not self.dispatch_authorized(call.room_id):
                        continue
                    heard += 1
                    await self.host._rtc_record_utterance(call.room_id, call.call_id, event["role"], event["text"][:8000],
                                                          event.get("id") or f"d{heard}")
                elif event["type"] == "audio":
                    call.frames_out += 1
                    self._mark(call, "voice_audio_first")
                    await self._send_consumer(call, {"type": "audio", "pcm": _b64(event["pcm"])})
                elif event["type"] == "hangup":  # the voice ended the call after the caller's goodbye
                    await self.hangup(call.room_id, requested_by=self.me[0], reason=VOICE_HANGUP_REASON)
                    return
                elif event["type"] == "error":
                    logger.warning("Matrix RTC: voice session error: %s", event.get("message"))
                elif event["type"] == "closed":
                    reason = str(event.get("reason") or "")
                    break
        except Exception as exc:
            logger.warning("Matrix RTC: voice session lost: %s", _safe(exc))
        if call.direct is direct and call.state != "ended":
            await self._end(call, reason or "voice session ended")

    async def _handoff(self, call: Call, text: str, delegation_id: str = "", *, quick: bool = False,
                       spoken: bool = False) -> None:
        """Delegated work goes to the call's backing room's normal text session, whatever the headcount: a group
        room's session for a group-backed call, the DM for a DM-backed one. Group-call speech is unattributed and
        is admitted as the call itself (never as the controller), only while room authorization holds for every
        eligible participant. The voice layer never approves or operates anything; the room session does the work
        under its normal dispatch and approval cards, and only its request-correlated answer comes back."""
        if not self.dispatch_authorized(call.room_id):  # not everyone on the call is someone Kip takes requests from
            await self._refuse(call, delegation_id, "not_authorized")
            return
        users = sorted({m.user_id for m in self._participants(call)})
        # Attributed only in the call room's own 1:1 DM with only its owner on the call.
        attributed = (users == [call.controller] and self.joined.get(call.room_id, set()) == {self.me[0], call.controller}
                      and await self.host._is_dm_room(call.room_id))
        request_id = f"rtc-{uuid.uuid4().hex}"
        call.pending[request_id], call.delegations = delegation_id, call.delegations + 1
        try:
            await self.host._rtc_deliver_voice_request(call.room_id, call.controller, text, request_id=request_id,
                                                       attributed=attributed, **({"quick": True} if quick else {}),
                                                       **({"spoken": True} if spoken else {}))
        except Exception as exc:
            call.pending.pop(request_id, None)
            logger.warning("Matrix RTC: voice request delivery failed: %s", _safe(exc))
            await self._refuse(call, delegation_id, "not_delivered")

    async def _refuse(self, call: Call, delegation_id: str, error: str) -> None:
        if call.direct is not None:
            await self._direct_result(call, delegation_id, "", False, error)

    # ── internals ──────────────────────────────────────────────────────────────────────────────
    def _check_live(self, call: Call) -> None:
        if call.state == "ended":
            raise _Aborted()

    async def _join(self, call: Call) -> None:
        """Publish our membership, get the SFU token, start the consumer, share keys. Every await is followed by
        a liveness check: a hangup during the join wins, and whatever this join already created is released."""
        try:
            await self._join_steps(call)
        except _Aborted:
            await self._release(call)
            raise

    async def _join_steps(self, call: Call) -> None:
        service = await self._discover_service()
        self._check_live(call)
        joined_now = await self._refresh_joined(call.room_id)
        if call.controller not in joined_now:
            raise CallError("the user who answered is no longer in this room")
        # The session's prior membership is the room as it is now, not whoever happens to be in the call first.
        call.prior_members = {u for u in joined_now if u != self.me[0]}
        self._check_live(call)
        user, device = self.me
        call.mode = await self._mode_for(call)
        self._check_live(call)
        # From here peers may see us and send keys: accept them (buffered for the consumer's connect).
        call.state = "joining"
        call.own_index, call.own_key = 0, secrets.token_bytes(p.MEDIA_KEY_BYTES)
        call.created_ts = int(time.time() * 1000)
        call.published = True  # from the first send on, cleanup must retract
        if call.mode == p.MATRIX_2_0:
            call.member_id = str(uuid.uuid4())
            # Crash safety first (as matrix-js-sdk): the homeserver retracts us unless we keep restarting it.
            call.delay_id = await self._send_rtc_member(call.room_id, p.rtc_leave_content(call.member_id),
                                                        delay_ms=p.DELAYED_LEAVE_MS)
            self._check_live(call)
            content = p.rtc_membership_content(user_id=user, device_id=device, member_id=call.member_id, service_url=service)
            call.membership_event = await self._send_rtc_member(call.room_id, content)
            own, _ = p.parse_rtc_membership(call.room_id, user, content, call.membership_event, call.created_ts)
            state_key = ""
        else:
            state_key = p.member_state_key(user, device)
            with contextlib.suppress(Exception):  # older homeservers lack MSC4140: membership then just expires
                call.delay_id = await self._send_state(call.room_id, {}, state_key, delay_ms=p.DELAYED_LEAVE_MS)
            self._check_live(call)
            content = p.membership_content(device_id=device, user_id=user, service_url=service, room_id=call.room_id,
                                           created_ts=call.created_ts, expires_ms=MEMBERSHIP_EXPIRES_MS)
            call.membership_event = await self._send_state(call.room_id, content, state_key)
            own = p.parse_membership(call.room_id, user, state_key, content, call.membership_event, call.created_ts)
        self._check_live(call)
        self.members.setdefault(call.room_id, {})[(user, device)] = own
        call.own_identity = own.livekit_identity
        call.sfu = await self._sfu_token(service, call)  # a broken SFU setup fails the call now, not at pickup
        self._check_live(call)
        if call.consumer is not None:  # never orphan an earlier consumer
            with contextlib.suppress(Exception):
                await call.consumer.close()
        # Started now so pickup does not wait for its process start, but idle: no media, no provider session
        # until an eligible participant is on the call (``_sync_voice``). Ringing needs only the Matrix side.
        call.consumer = await self._launch_consumer(call)
        if call.state == "ended":
            raise _Aborted()
        if len(call.own_key) != p.MEDIA_KEY_BYTES:
            raise _Aborted()
        self._spawn(call, self._consume(call, call.consumer))
        self._spawn(call, self._refresh_membership(call, content, state_key))
        if call.delay_id:
            self._spawn(call, self._restart_delayed_leave(call))
        call.state = "calling"
        await self._reconcile(call)
        await self._sync_voice(call)

    # ── the voice runs only while an eligible participant is on the call ───────────────────────
    def _kick_voice(self, call: Call) -> None:
        task = asyncio.ensure_future(self._sync_voice(call))
        self._voice_tasks.add(task)
        task.add_done_callback(self._voice_tasks.discard)
        task.add_done_callback(_log_task_error)

    async def _voice_wanted(self, call: Call) -> bool:
        """Someone is an eligible participant: room-joined, active call membership, prior member or verified newcomer,
        on a trusted device. A ring, a notification, an SFU participant or a bare membership is not enough."""
        for m in self._participants(call):
            if await self._device_trusted(m.user_id, m.device_id):
                return True
        return False

    async def _sync_voice(self, call: Call) -> None:
        """Start or stop the voice to match whether anyone eligible is on the call. One pass at a time per call,
        re-checked after every step, so a quick leave/rejoin always settles on the current presence with at most one
        consumer; while anyone eligible stays, the same consumer and provider session keep running."""
        async with call.voice_lock:
            while call.state in {"calling", "active"}:
                want = await self._voice_wanted(call)
                if call.state not in {"calling", "active"} or want == (call.voice == "on"):
                    return
                try:
                    await (self._voice_start(call) if want else self._voice_stop(call))
                except Exception as exc:
                    await self._end(call, f"voice start failed: {_safe(exc)}")
                    return

    async def _voice_start(self, call: Call) -> None:
        if call.consumer is None:
            consumer = await self._launch_consumer(call)
            if call.state not in {"calling", "active"}:
                with contextlib.suppress(Exception):
                    await consumer.close()
                return
            call.consumer = consumer
            self._spawn(call, self._consume(call, consumer))
        call.voice_choice = await self._voice_choice(call)
        livekit_url, jwt = await self._voice_token(call)
        if call.state not in {"calling", "active"} or len(call.own_key) != p.MEDIA_KEY_BYTES:
            return
        call.voice, call.connected = "on", True
        logger.info("Matrix RTC: voice started for call %s", call.call_id)
        await self._send_consumer(call, {
            "type": "connect", "call_id": call.call_id, "livekit_url": livekit_url, "jwt": jwt,
            "identity": call.own_identity, "e2ee": dict(p.E2EE_PARAMS), "mode": call.mode,
            "own_key": {"index": call.own_index, "key": _b64(call.own_key)},
            "remote_keys": [{"identity": ident, "index": i, "key": _b64(k)}
                            for ident, ks in call.remote_keys.items() for i, k in ks.items()],
            "peer": call.controller, "direction": call.direction, "media": self._voice_media(call)})
        await self._push_members(call)

    async def _voice_stop(self, call: Call) -> None:
        """Close the voice model's session and the media (the consumer); Kip stays in the call. Answers to requests
        still in flight stay in the room's session: never posted, never spoken into a later session."""
        consumer, call.consumer, call.voice = call.consumer, None, "off"
        direct, call.direct = call.direct, None
        call.pending.clear()
        if direct is not None:
            with contextlib.suppress(Exception):
                await direct.close()
        logger.info("Matrix RTC: voice stopped for call %s (nobody eligible is on the call; memberships: %s)",
                    call.call_id, self._membership_summary(call.room_id))
        if consumer is not None:
            with contextlib.suppress(Exception):
                await consumer.close()

    async def _voice_token(self, call: Call) -> tuple[str, str]:
        cached, call.sfu = call.sfu, None
        if cached is not None and _jwt_exp(cached[1]) > time.time() + JWT_MIN_TTL_S:
            return cached
        return await self._sfu_token(await self._discover_service(), call)

    async def _end(self, call: Call, reason: str) -> None:
        if call.state == "ended":
            return
        call.state, call.ended_reason = "ended", reason
        waiting = tuple(call.pending)  # spoken requests of this call still in their turns: no voice waits for them now
        call.pending.clear()  # answers arriving after hangup are never spoken (not even into a later call)
        logger.info("Matrix RTC: call %s in %s ended (%s)", call.call_id, call.room_id, reason)
        if call.marks:
            start = min(call.marks.values())
            logger.info("Matrix RTC: call %s timing: %s; pcm frames in=%d out=%d", call.call_id,
                        " ".join(f"{k}=+{v - start:.2f}s" for k, v in sorted(call.marks.items(), key=lambda kv: kv[1])),
                        call.frames_in, call.frames_out)
        current = asyncio.current_task()
        for task in call.tasks:
            if task is not current and not task.done():
                task.cancel()
        if not call.published and call.direction == "incoming" and call.notification_event and "answer" not in reason:
            with contextlib.suppress(Exception):
                await self._send_event(call.room_id, p.DECLINE_EVENT, {
                    "m.relates_to": {"rel_type": "m.reference", "event_id": call.notification_event}})
        await self._release(call)
        if call.connected:  # the room leaves call mode: one wake of its session, the call's end and anything unread
            try:
                await self.host._rtc_call_ended(call.room_id, call.call_id, reason, waiting)
            except Exception as exc:
                logger.warning("Matrix RTC: call-end delivery for %s failed: %s", call.room_id, _safe(exc))

    async def _release(self, call: Call) -> None:
        """Idempotent: kill the consumer, retract our membership and its delayed leave, forget keys. Called by
        ``_end`` and again by a join that discovers mid-way that the call ended (it may have created more)."""
        call.own_key = b""
        call.remote_keys.clear()
        call.voice, call.sfu = "off", None
        direct, call.direct = call.direct, None
        if direct is not None:
            with contextlib.suppress(Exception):
                await direct.close()
        consumer, call.consumer = call.consumer, None
        if consumer is not None:
            with contextlib.suppress(Exception):
                await consumer.close()
            call.consumer = consumer  # kept for status (pid); closed
        if call.published and not call.left:
            call.left = True
            user, device = self.me
            try:
                if call.mode == p.MATRIX_2_0 and call.member_id:
                    await self._send_rtc_member(call.room_id, p.rtc_leave_content(call.member_id))
                else:
                    await self._send_state(call.room_id, {}, p.member_state_key(user, device))
                left = True
            except Exception as exc:
                left = False  # the armed delayed leave still retracts us within its delay
                logger.warning("Matrix RTC: leave failed (%s); relying on the delayed leave", _safe(exc))
            if left and call.delay_id:
                with contextlib.suppress(Exception):
                    await self._update_delayed(call.delay_id, "cancel")
            self.members.get(call.room_id, {}).pop((user, device), None)

    async def _ring_timeout(self, call: Call) -> None:
        await asyncio.sleep(self.config.ring_timeout_s)
        if call.state == "ringing":
            await self._end(call, "not answered")
        elif call.state == "calling" and not self._participants(call):
            await self._end(call, "no answer")

    @staticmethod
    def _still_ringing_out(call: Call) -> bool:
        """An outgoing call nobody has answered yet: only the ring timeout ends it, not the alone grace."""
        return call.direction == "outgoing" and call.state == "calling"

    async def _hangup_if_alone(self, call: Call) -> None:
        await asyncio.sleep(ALONE_GRACE_S)
        if call.state in {"calling", "active"} and not self._participants(call) and not self._still_ringing_out(call):
            await self._end(call, "everyone else left")

    async def _refresh_membership(self, call: Call, content: dict, state_key: str) -> None:
        while call.state in {"calling", "active"}:
            await asyncio.sleep(REFRESH_EVERY_S)
            if call.state not in {"calling", "active"}:
                return
            with contextlib.suppress(Exception):
                if call.mode == p.MATRIX_2_0:  # a sticky event lasts at most an hour: re-send it
                    await self._send_rtc_member(call.room_id, content)
                else:
                    elapsed = int(time.time() * 1000) - call.created_ts
                    await self._send_state(call.room_id, dict(content, expires=elapsed + MEMBERSHIP_EXPIRES_MS), state_key)

    async def _restart_delayed_leave(self, call: Call) -> None:
        while call.state in {"calling", "active"} and call.delay_id:
            await asyncio.sleep(p.DELAYED_LEAVE_RESTART_S)
            if call.state not in {"calling", "active"}:
                return
            try:
                await self._update_delayed(call.delay_id, "restart")
            except Exception as exc:
                logger.warning("Matrix RTC: delayed leave could not be restarted (%s); ending the call", _safe(exc))
                await self._end(call, "lost crash-safety lease")
                return

    async def _send_key_to(self, call: Call, member: p.Membership) -> None:
        if member.user_id == self.me[0] or (member.user_id, member.device_id) not in {
                (m.user_id, m.device_id) for m in self._participants(call)}:
            return  # media keys go to the call's eligible participants only
        if call.state == "ended" or len(call.own_key) != p.MEDIA_KEY_BYTES:
            return  # never distribute an empty or wrong-length key
        crypto = getattr(self.client, "crypto", None)
        if crypto is None:
            raise CallError("end-to-end encryption is unavailable; refusing to send call media keys")
        device = await crypto.get_or_fetch_device(member.user_id, member.device_id)
        if device is None:
            logger.warning("Matrix RTC: no device keys for %s/%s; not sharing the media key",
                           member.user_id, member.device_id)
            return
        if not await self._device_trusted(member.user_id, member.device_id, device):
            logger.warning("Matrix RTC: %s/%s is not a trusted device; not sharing the media key",
                           member.user_id, member.device_id)
            return
        if call.state == "ended" or len(call.own_key) != p.MEDIA_KEY_BYTES:
            return
        user, own_device = self.me
        content = p.keys_content(room_id=call.room_id, user_id=user, device_id=own_device,
                                 index=call.own_index, key=call.own_key, member_id=call.member_id)
        from mautrix.types import EventType
        await crypto.send_encrypted_to_device(device, EventType.find(p.KEYS_EVENT, EventType.Class.TO_DEVICE), content)
        call.keyed_devices.add((member.user_id, member.device_id))

    async def _rotate_own_key(self, call: Call) -> None:
        call.own_index = (call.own_index + 1) % (p.MAX_KEY_INDEX + 1)
        call.own_key = secrets.token_bytes(p.MEDIA_KEY_BYTES)
        for member in self._participants(call):
            await self._send_key_to(call, member)
        await asyncio.sleep(USE_KEY_DELAY_S)
        if call.consumer and call.state in {"calling", "active"} and len(call.own_key) == p.MEDIA_KEY_BYTES:
            await self._send_consumer(call, {"type": "own_key", "index": call.own_index, "key": _b64(call.own_key)})

    async def _push_members(self, call: Call) -> None:
        if call.consumer:
            await self._send_consumer(call, {"type": "members", "identities": [m.livekit_identity for m in self._participants(call)]})

    async def _send_consumer(self, call: Call, message: dict) -> None:
        """Every gateway→consumer message: bounded; a consumer that stops reading is killed and the call ends."""
        consumer = call.consumer
        if consumer is None or call.state == "ended" or (call.voice != "on" and message.get("type") != "connect"):
            return  # an idle consumer gets nothing: no keys, roster, context or replies before its connect
        try:
            await consumer.send(message)
        except ConsumerTimeout:
            await self._end(call, "voice consumer stopped responding")

    async def _device_trusted(self, user_id: str, device_id: str, device: Any = None, *, minimum: int = 0) -> bool:
        crypto = getattr(self.client, "crypto", None)
        if crypto is None:
            return False
        if device is None:
            device = await crypto.get_or_fetch_device(user_id, device_id)
        if device is None:
            return False
        required = TRUST_LEVELS.get(self.config.min_device_trust)
        if required is None:  # an unknown setting never weakens the check
            required = TRUST_LEVELS["cross_signed_tofu"]
        required = max(required, minimum)
        try:
            trust = await crypto.resolve_trust(device)
        except Exception:
            return False
        return int(trust) >= required

    def _voice_instructions(self, call: Call) -> str:
        """The voice's system prompt, built fresh for this call (in the room's profile scope, by the caller) the way
        Hermes assembles a session's: ``agent.system_prompt.build_spoken_system_prompt`` for the ``voice`` platform.
        Its hint is ``PLATFORM_HINTS["voice"]``, which config's ``platform_hints.voice`` appends to or replaces."""
        from agent.system_prompt import build_spoken_system_prompt
        choice = call.voice_choice or {}
        return build_spoken_system_prompt(platform="voice", model=str(choice.get("model") or ""),
                                          provider=str(choice.get("provider") or ""))

    async def _launch_consumer(self, call: Call) -> ConsumerSession:
        if self._consumer_factory is not None:
            return await self._consumer_factory(call)
        if not self.config.consumer_command:
            raise CallError("no voice consumer is configured (MATRIX_RTC_CONSUMER_COMMAND)")
        return await launch_subprocess(self.config.consumer_command, cwd=self.config.consumer_cwd or None)

    async def _discover_service(self) -> str:
        if self._service_url:
            return self._service_url
        url = self.config.service_url
        if not url:
            url = await self._discover_from_homeserver()
        self._check_url(url, "MatrixRTC authorization service")
        self._service_url = url.rstrip("/")
        return self._service_url

    async def _discover_from_homeserver(self) -> str:
        from mautrix.api import Method, Path
        with contextlib.suppress(Exception):
            resp = await self.client.api.request(Method.GET, Path.unstable["org.matrix.msc4143"].rtc.transports)
            for t in (resp or {}).get("rtc_transports") or ():
                if isinstance(t, dict) and t.get("type") in {"livekit", "m.livekit"} and t.get("livekit_service_url"):
                    return str(t["livekit_service_url"])
        server = str(self.client.mxid).split(":", 1)[1]
        for base in (f"https://{server}", str(self.host._homeserver).rstrip("/")):
            with contextlib.suppress(Exception):
                data = await self._get_json(f"{base}/.well-known/matrix/client")
                for t in data.get("org.matrix.msc4143.rtc_foci") or ():
                    if isinstance(t, dict) and t.get("type") == "livekit" and t.get("livekit_service_url"):
                        return str(t["livekit_service_url"])
        raise CallError("this homeserver advertises no MatrixRTC (LiveKit) transport")

    async def _sfu_token(self, service: str, call: Call) -> tuple[str, str]:
        from mautrix.api import Method, Path
        user, device = self.me
        openid = await self.client.api.request(Method.POST, Path.v3.user[user].openid.request_token, {})
        token = {k: openid.get(k) for k in ("access_token", "token_type", "matrix_server_name", "expires_in")}
        # We publish media under a livekit_service_url transport, so (like Element Call's publishers) we use the
        # legacy endpoint: it assigns the "{user}:{device}" identity every client maps our media keys to.
        data = await self._post_json(f"{service}/sfu/get", {"room": call.room_id, "device_id": device, "openid_token": token})
        identity = f"{user}:{device}"
        livekit_url, jwt = data.get("url"), data.get("jwt")
        if not isinstance(livekit_url, str) or not isinstance(jwt, str) or jwt.count(".") != 2:
            raise CallError("the MatrixRTC authorization service returned no usable SFU token")
        self._check_url(livekit_url, "LiveKit SFU", websocket=True)
        claims = _jwt_claims(jwt)
        if claims.get("sub") != identity or not (claims.get("video") or {}).get("roomJoin"):
            raise CallError("the SFU token is not scoped to this device's call membership")
        if int(claims.get("exp") or 0) < time.time() + JWT_MIN_TTL_S:
            raise CallError("the SFU token is already expired")
        _check_jwt_room(claims, call.room_id)
        return livekit_url, jwt

    def _check_url(self, url: str, what: str, *, websocket: bool = False) -> None:
        parsed = urlparse(url or "")
        secure = {"wss"} if websocket else {"https"}
        loopback = parsed.hostname in {"127.0.0.1", "::1", "localhost"}
        if parsed.scheme in secure:
            return
        if self.config.allow_insecure_loopback and loopback and parsed.scheme in ({"ws"} if websocket else {"http"}):
            return
        raise CallError(f"refusing a non-TLS {what} URL")

    async def _session(self) -> Any:
        self._require_owner_loop()  # never bind the shared session to a foreign (short-lived) loop
        if self._http is None:
            import aiohttp
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_S),
                                               headers={"User-Agent": "Hermes-Agent MatrixRTC"})
            self._owns_http = True
        return self._http

    async def _get_json(self, url: str) -> dict:
        session = await self._session()
        async with session.get(url, allow_redirects=False) as resp:
            if resp.status != 200:
                raise CallError(f"{url} answered HTTP {resp.status}")
            return await resp.json(content_type=None)

    async def _post_json(self, url: str, body: dict) -> dict:
        session = await self._session()
        async with session.post(url, json=body, allow_redirects=False) as resp:
            if resp.status != 200:
                text = (await resp.text())[:200]
                raise CallError(f"the MatrixRTC authorization service refused the token request (HTTP {resp.status}: {text})")
            return await resp.json(content_type=None)

    async def _mode_for(self, call: Call) -> str:
        if self.config.mode in {p.MATRIX_2_0, p.COMPATIBILITY}:
            return self.config.mode
        peers = self._participants(call)
        if peers:  # answer in the participants' own encoding so their clients can map our identity
            return max(peers, key=lambda m: m.created_ts).mode
        return p.MATRIX_2_0 if await self._sticky_supported() else p.COMPATIBILITY

    async def _sticky_supported(self) -> bool:
        if not hasattr(self, "_sticky"):
            from mautrix.api import Method, Path
            try:
                versions = await self.client.api.request(Method.GET, Path.versions)
            except Exception:
                return False  # this time only: a failed probe is never cached
            self._sticky = bool((versions.get("unstable_features") or {}).get(p.STICKY_FEATURE))
        return self._sticky

    async def _send_state(self, room_id: str, content: dict, state_key: str, *, delay_ms: Optional[int] = None) -> str:
        from mautrix.api import Method, Path
        from mautrix.types import EventType, RoomID
        event_type = EventType.find(p.MEMBER_EVENT, EventType.Class.STATE)
        if delay_ms is None:
            return str(await self.client.send_state_event(RoomID(room_id), event_type, content, state_key=state_key))
        resp = await self.client.api.request(Method.PUT, Path.v3.rooms[room_id].state[event_type][state_key], content,
                                             query_params={p.DELAY_QUERY: str(int(delay_ms))})
        return str(resp["delay_id"])

    async def _send_rtc_member(self, room_id: str, content: dict, *, delay_ms: Optional[int] = None) -> str:
        """A sticky (MSC4354) membership event, megolm-encrypted in encrypted rooms; with ``delay_ms`` an
        MSC4140 delayed event whose ``delay_id`` is returned."""
        from mautrix.api import Method, Path
        from mautrix.types import EventType, RoomID
        event_type = EventType.find(p.RTC_MEMBER_EVENT, EventType.Class.MESSAGE)
        query = {p.STICKY_QUERY: str(p.MEMBERSHIP_STICKY_MS)}
        if delay_ms is None:
            return str(await self.client.send_message_event(RoomID(room_id), event_type, content, query_params=query))
        wire_type, wire_content = event_type, content
        if getattr(self.client, "crypto", None) and await self.client.state_store.is_encrypted(RoomID(room_id)):
            wire_content, wire_type = await self.client.encrypt(RoomID(room_id), event_type, content), EventType.ROOM_ENCRYPTED
        resp = await self.client.api.request(
            Method.PUT, Path.v3.rooms[room_id].send[wire_type][self.client.api.get_txn_id()],
            wire_content.serialize() if hasattr(wire_content, "serialize") else wire_content,
            query_params={**query, p.DELAY_QUERY: str(int(delay_ms))})
        return str(resp["delay_id"])

    async def _update_delayed(self, delay_id: str, action: str) -> None:
        from mautrix.api import Method, Path
        base = Path.unstable["org.matrix.msc4140"].delayed_events[delay_id]
        try:
            await self.client.api.request(Method.POST, base[action], {})
        except Exception:  # pre-split endpoint form
            await self.client.api.request(Method.POST, base, {"action": action})

    async def _send_event(self, room_id: str, event_type: str, content: dict) -> str:
        from mautrix.types import EventType, RoomID
        event_id = await self.client.send_message_event(
            RoomID(room_id), EventType.find(event_type, EventType.Class.MESSAGE), content)
        return str(event_id)

    async def _notice(self, room_id: str, text: str) -> None:
        with contextlib.suppress(Exception):
            await self.host.send(room_id, text)

    def _spawn(self, call: Call, coro: Awaitable) -> None:
        task = asyncio.ensure_future(coro)
        call.tasks.append(task)
        task.add_done_callback(_log_task_error)


def _content_dict(evt: Any) -> dict:
    content = getattr(evt, "content", None)
    if content is None:
        return {}
    if isinstance(content, dict):
        return content
    serialize = getattr(content, "serialize", None)
    if callable(serialize):
        with contextlib.suppress(Exception):
            data = serialize()
            if isinstance(data, dict):
                return data
    return dict(getattr(content, "__dict__", {}) or {})


def _check_jwt_room(claims: dict, room_id: str) -> None:
    """The token must admit us to THIS room's call, not some other LiveKit room."""
    if (claims.get("video") or {}).get("room") not in p.livekit_room_aliases(room_id):
        raise CallError("the SFU token is for a different call room")


def _jwt_claims(jwt: str) -> dict:
    with contextlib.suppress(Exception):
        payload = jwt.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    return {}


def _jwt_exp(jwt: str) -> float:
    exp = _jwt_claims(jwt).get("exp")
    return exp if isinstance(exp, (int, float)) else 0


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _safe(exc: BaseException) -> str:
    return (str(exc) or type(exc).__name__)[:200]


def _log_task_error(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("Matrix RTC: background task failed: %s", _safe(task.exception()))
