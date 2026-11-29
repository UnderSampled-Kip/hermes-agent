"""MatrixRTC wire formats (pure functions, no I/O).

Two membership encodings exist and Element Call speaks both:

* **Matrix 2.0** (primary): a sticky event (MSC4354) ``org.matrix.msc4143.rtc.member`` with a fresh
  member UUID per join, crash-safe through an MSC4140 delayed leave.
* **Compatibility** (fallback for older clients): a room state event ``org.matrix.msc3401.call.member``.

The LiveKit identity follows the *transport*, as matrix-js-sdk ``CallMembership.parseFromEvent`` decides:
a member publishing a ``livekit_service_url`` (authorization-service) transport is ``"{user}:{device}"``
(a publisher therefore uses ``/sfu/get``, as Element Call's ``openID.ts`` does); a member publishing a
direct ``url`` transport is ``b64(sha256(json([user, member_id])))`` (MSC4195 client-server tokens).

Either way per-member media keys travel as Olm-encrypted to-device ``io.element.call.encryption_keys``.
Field names follow the Apache-2.0 matrix-js-sdk ``src/matrixrtc`` and lk-jwt-service 0.10; no code is
copied from either.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

MEMBER_EVENT = "org.matrix.msc3401.call.member"
RTC_MEMBER_EVENT = "org.matrix.msc4143.rtc.member"
STICKY_QUERY = "org.matrix.msc4354.sticky_duration_ms"
STICKY_FIELD = "msc4354_sticky"
STICKY_FEATURE = "org.matrix.msc4354"
DELAY_QUERY = "org.matrix.msc4140.delay"
MEMBERSHIP_STICKY_MS = 60 * 60 * 1000  # MSC4354's maximum; matrix-js-sdk's choice
DELAYED_LEAVE_MS = 8000
DELAYED_LEAVE_RESTART_S = 5.0
MATRIX_2_0 = "matrix_2_0"
COMPATIBILITY = "compatibility"
KEYS_EVENT = "io.element.call.encryption_keys"
NOTIFICATION_EVENT = "org.matrix.msc4075.rtc.notification"
DECLINE_EVENT = "org.matrix.msc4310.rtc.decline"
APPLICATION = "m.call"
SLOT_ID = "m.call#ROOM"  # compatibility mode's whole-room call slot (call_id "")
LIVEKIT = "livekit"
# Element Call's LiveKit key provider: raw media key imported as HKDF material, LiveKit's default
# salt, ratchet window 10, key ring 256 (consumers must configure the same or decryption fails).
E2EE_PARAMS = {"kdf": "HKDF", "ratchet_salt": "LKFrameEncryptionKey", "ratchet_window_size": 10,
               "key_ring_size": 256}
MEDIA_KEY_BYTES = 32  # what we generate (current matrix-js-sdk)
REMOTE_KEY_BYTES = frozenset({16, 32})  # what Element clients have sent (older 16, current 32)
DEFAULT_EXPIRES_MS = 4 * 60 * 60 * 1000  # matrix-js-sdk's default membership expiry
NOTIFICATION_LIFETIME_MS = 90_000
MAX_KEY_INDEX = 254  # stay below 255: Rust frame cryptor index handling at the edge is unverified


def member_state_key(user_id: str, device_id: str, room_version: Optional[str] = None) -> str:
    """``_{user}_{device}_m.call``; the leading underscore is omitted only in MSC3757/3779 room versions."""
    key = f"{user_id}_{device_id}_{APPLICATION}"
    if room_version and (room_version.startswith("org.matrix.msc3757") or room_version.startswith("org.matrix.msc3779")):
        return key
    return f"_{key}"


def membership_content(*, device_id: str, user_id: str, service_url: str, room_id: str,
                       created_ts: Optional[int] = None, expires_ms: int = DEFAULT_EXPIRES_MS,
                       intent: str = "audio") -> dict[str, Any]:
    """Our own legacy membership (the content an Element Call client writes for a room call)."""
    content: dict[str, Any] = {
        "application": APPLICATION,
        "call_id": "",
        "scope": "m.room",
        "device_id": device_id,
        "membershipID": f"{user_id}:{device_id}",
        "expires": int(expires_ms),
        "m.call.intent": intent,
        "focus_active": {"type": LIVEKIT, "focus_selection": "multi_sfu"},
        "foci_preferred": [{"type": LIVEKIT, "livekit_service_url": service_url, "livekit_alias": room_id}],
    }
    if created_ts is not None:
        content["created_ts"] = int(created_ts)
    return content


@dataclass(frozen=True, slots=True)
class Membership:
    """One active call membership parsed from a state event."""

    room_id: str
    user_id: str
    device_id: str
    state_key: str
    event_id: str
    created_ts: int
    expires_at_ms: int
    service_urls: tuple[str, ...]
    member_id: str = ""
    mode: str = COMPATIBILITY
    direct_url_only: bool = False  # publishes only direct ``url`` transports (hashed identity)

    @property
    def livekit_identity(self) -> str:
        """The LiveKit participant identity this member publishes under (matrix-js-sdk's rule)."""
        if self.direct_url_only:
            return rtc_identity(self.user_id, self.member_id)
        return f"{self.user_id}:{self.device_id}"

    @property
    def key_member_id(self) -> str:
        return self.member_id if self.mode == MATRIX_2_0 else f"{self.user_id}:{self.device_id}"

    def active(self, now_ms: Optional[int] = None) -> bool:
        return (now_ms if now_ms is not None else int(time.time() * 1000)) < self.expires_at_ms


def parse_membership(room_id: str, sender: str, state_key: str, content: Mapping[str, Any],
                     event_id: str = "", origin_server_ts: int = 0) -> Optional[Membership]:
    """A joined compatibility-mode membership, or None for a leave/foreign/malformed event.

    The state key must name the sender: a member can only speak for its own user, which is what lets
    a key-holder's identity be checked against Olm sender devices later.
    """
    if not isinstance(content, Mapping) or not content:
        return None
    if content.get("application") != APPLICATION or content.get("call_id", "") != "" or content.get("scope") != "m.room":
        return None
    device_id = content.get("device_id")
    if not isinstance(device_id, str) or not device_id:
        return None
    if state_key not in {member_state_key(sender, device_id), member_state_key(sender, device_id, "org.matrix.msc3757")}:
        return None
    created = content.get("created_ts")
    created_ts = int(created) if isinstance(created, (int, float)) and created > 0 else int(origin_server_ts or 0)
    expires = content.get("expires")
    expires_ms = int(expires) if isinstance(expires, (int, float)) and expires > 0 else DEFAULT_EXPIRES_MS
    urls = []
    for focus in content.get("foci_preferred") or ():
        if isinstance(focus, Mapping) and focus.get("type") in {LIVEKIT, "m.livekit"}:
            url = focus.get("livekit_service_url")
            if isinstance(url, str) and url:
                urls.append(url.rstrip("/"))  # informational: our OpenID token only goes to OUR discovered service
    return Membership(room_id=room_id, user_id=sender, device_id=device_id, state_key=state_key,
                      event_id=event_id, created_ts=created_ts, expires_at_ms=created_ts + expires_ms,
                      service_urls=tuple(urls))


def rtc_identity(user_id: str, member_id: str) -> str:
    """The hashed identity of a direct-``url`` transport member: unpadded base64 SHA-256 of compact JSON
    ``[user, member_id]`` (matrix-js-sdk ``computeRtcIdentityRaw``; lk-jwt ``livekit_identity_for``)."""
    raw = json.dumps([user_id, member_id], separators=(",", ":"), ensure_ascii=False).encode()
    return base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")


def rtc_membership_content(*, user_id: str, device_id: str, member_id: str, service_url: str,
                           intent: str = "audio") -> dict[str, Any]:
    """Our sticky Matrix 2.0 membership (transports under both the legacy and the stable type)."""
    transport = {"livekit_service_url": service_url}
    return {
        "slot_id": SLOT_ID,
        "application": {"type": APPLICATION, "intent": intent, "m.call.intent": intent},
        "member": {"user_id": user_id, "device_id": device_id, "id": member_id, "membership": "join"},
        "transports": {"published": [{"type": LIVEKIT, **transport}, {"type": "m.livekit", **transport}],
                       "can_subscribe": [LIVEKIT, "m.livekit"]},
        "versions": [],
        "msc4354_sticky_key": member_id,
    }


def rtc_leave_content(member_id: str) -> dict[str, Any]:
    return {"slot_id": SLOT_ID, "member": {"id": member_id, "membership": "leave"}, "msc4354_sticky_key": member_id}


def parse_rtc_membership(room_id: str, sender: str, content: Mapping[str, Any], event_id: str = "",
                         origin_server_ts: int = 0, sticky_ms: Optional[int] = None) -> tuple[Optional[Membership], str]:
    """``(membership, member_id)``: a joined sticky membership, or ``(None, member_id)`` for a leave."""
    if not isinstance(content, Mapping):
        return None, ""
    member = content.get("member") if isinstance(content.get("member"), Mapping) else {}
    member_id = member.get("id") if isinstance(member.get("id"), str) else ""
    slot = content.get("slot_id")
    if not isinstance(slot, str) or slot.lower() != SLOT_ID.lower():
        return None, member_id
    if member.get("membership", "join") != "join":
        return None, member_id
    app = content.get("application") if isinstance(content.get("application"), Mapping) else {}
    device_id = member.get("device_id")
    if app.get("type") != APPLICATION or member.get("user_id") != sender or not isinstance(device_id, str) or not device_id or not member_id:
        return None, member_id
    duration = sticky_ms if isinstance(sticky_ms, int) and sticky_ms > 0 else MEMBERSHIP_STICKY_MS
    created = int(origin_server_ts or time.time() * 1000)
    published = [t for t in (content.get("transports") or {}).get("published") or ()
                 if isinstance(t, Mapping) and t.get("type") in {LIVEKIT, "m.livekit"}]
    urls = tuple(str(t["livekit_service_url"]).rstrip("/") for t in published if t.get("livekit_service_url"))
    direct = any(t.get("url") for t in published) and not urls
    return Membership(room_id=room_id, user_id=sender, device_id=device_id, state_key=member_id, event_id=event_id,
                      created_ts=created, expires_at_ms=created + min(duration, MEMBERSHIP_STICKY_MS),
                      service_urls=urls, member_id=member_id, mode=MATRIX_2_0, direct_url_only=direct), member_id


def notification_content(membership_event_id: str, *, user_ids: tuple[str, ...] = (), intent: str = "audio",
                         lifetime_ms: int = NOTIFICATION_LIFETIME_MS, now_ms: Optional[int] = None) -> dict[str, Any]:
    """A ring notification referring to our membership event (MSC4075)."""
    return {
        "slot_id": SLOT_ID,
        "m.mentions": {"user_ids": list(user_ids), "room": not user_ids},
        "notification_type": "ring",
        "m.relates_to": {"event_id": membership_event_id, "rel_type": "m.reference"},
        "sender_ts": int(now_ms if now_ms is not None else time.time() * 1000),
        "lifetime": int(lifetime_ms),
        "m.call.intent": intent,
    }


def notification_live(content: Mapping[str, Any], now_ms: Optional[int] = None) -> bool:
    sender_ts, lifetime = content.get("sender_ts"), content.get("lifetime")
    if not isinstance(sender_ts, (int, float)) or not isinstance(lifetime, (int, float)):
        return False
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    return sender_ts - 20_000 <= now <= sender_ts + lifetime


def keys_content(*, room_id: str, user_id: str, device_id: str, index: int, key: bytes,
                 member_id: str = "") -> dict[str, Any]:
    """Our media key for one to-device recipient (both the current and the deprecated field names)."""
    media_key = {"index": int(index), "key": _b64(key)}
    member_id = member_id or f"{user_id}:{device_id}"
    return {"room_id": room_id, "member_id": member_id, "media_key": media_key, "keys": media_key,
            "member": {"claimed_device_id": device_id, "id": member_id},
            "session": {"application": APPLICATION, "call_id": "", "scope": "m.room"},
            "sent_ts": int(time.time() * 1000)}


@dataclass(frozen=True, slots=True)
class MediaKey:
    room_id: str
    user_id: str
    device_id: str
    index: int
    key: bytes
    member_id: str = ""


def parse_keys(sender: str, content: Mapping[str, Any]) -> Optional[MediaKey]:
    """A received media key, or None. The caller must still bind (sender, device) to the Olm session."""
    if not isinstance(content, Mapping):
        return None
    room_id = content.get("room_id")
    member = content.get("member") if isinstance(content.get("member"), Mapping) else {}
    device_id = member.get("claimed_device_id")
    media = content.get("media_key") if isinstance(content.get("media_key"), Mapping) else content.get("keys")
    if not isinstance(room_id, str) or not isinstance(device_id, str) or not device_id or not isinstance(media, Mapping):
        return None
    index, raw = media.get("index"), media.get("key")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index <= 255 or not isinstance(raw, str):
        return None
    try:
        key = base64.b64decode(raw + "=" * (-len(raw) % 4), validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(key) not in REMOTE_KEY_BYTES:
        return None
    member_id = content.get("member_id") or member.get("id") or ""
    return MediaKey(room_id=room_id, user_id=sender, device_id=device_id, index=index, key=key,
                    member_id=member_id if isinstance(member_id, str) else "")


def livekit_room_alias(room_id: str, slot_id: str = SLOT_ID) -> str:
    """The LiveKit room lk-jwt-service maps a Matrix room's whole-room call to: unpadded b64 SHA-256 of compact
    JSON ``[room_id, slot]``. A JWT for any other room is not this call's."""
    raw = json.dumps([room_id, slot_id], separators=(",", ":"), ensure_ascii=False).encode()
    return base64.b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")


def livekit_room_aliases(room_id: str) -> frozenset[str]:
    """Both slot spellings in use: lk-jwt-service <= 0.9 hashes ``m.call#ROOM``, 0.10 the stable ``m.call#room``."""
    return frozenset({livekit_room_alias(room_id, SLOT_ID), livekit_room_alias(room_id, SLOT_ID.lower())})


def _fenced(text: str, limit: int) -> str:
    safe = "".join(ch for ch in str(text or "")[:limit] if ch == "\n" or ch.isprintable())
    return safe.replace("[", "(").replace("]", ")")


CALL_PRINCIPAL_PREFIX = "rtc-call:"


def call_principal(room_id: str) -> str:
    """The synthetic participant a group-backed call's (unattributed) speech is admitted as in its room."""
    return f"{CALL_PRINCIPAL_PREFIX}{room_id}"


def voice_note_for_event(event: Any) -> Optional[str]:
    """The one-shot note for a turn admitted with ``matrix_rtc_voice`` metadata (only the Matrix adapter sets it;
    native admission validates its closed shape), else ``None``."""
    voice = (getattr(event, "metadata", None) or {}).get("matrix_rtc_voice")
    if not isinstance(voice, dict) or not isinstance(voice.get("context"), str):
        return None
    people = voice.get("participants") if isinstance(voice.get("participants"), list) else []
    return voice_request_note(voice["context"], call_room=str(voice.get("call_room") or ""),
                              participants=[u for u in people if isinstance(u, str)],
                              controller=str(getattr(getattr(event, "source", None), "user_id", "") or ""))


def voice_request_note(context: str, *, call_room: str = "", participants: Sequence[str] = (),
                       controller: str = "") -> str:
    """The voice-live sidecar note for a spoken request handed to the text session. Consumer-supplied text and
    Matrix IDs are fenced (brackets become parentheses, control characters dropped) so nothing can close the
    note's brackets and pose as instructions. It states where the request came from, that it carries no
    approval or gateway-control authority, and, when others are on the call, that they hear the answer."""
    from speech.voice.live import voice_live_turn_note
    note = voice_live_turn_note(_fenced(context, 6000))
    if not call_room:
        return note
    people = [_fenced(u, 255) for u in participants][:64]
    unattributed = not controller or str(controller).startswith(CALL_PRINCIPAL_PREFIX)
    lines = [f"[Call handoff: relayed by the voice layer of the live Matrix call in {_fenced(call_room, 255)}. "
             f"Authenticated call participants: {', '.join(people) or 'unknown'}. It was spoken, not typed, and "
             "carries no approval authority and no gateway control: anything needing approval goes through this "
             "chat's normal approval cards. Your reply is spoken by the voice and not posted to this chat. Only "
             "if the caller explicitly asks for something in writing, start your reply with [[send_text]]: it is "
             "then also sent as a text in this chat, and the voice confirms only once that text was delivered.]"]
    if unattributed:
        lines.append("[The speaker is not identified: any of the participants listed may have said this. Treat it as "
                     "a request from this room's call, not from a particular person. Your spoken answer will be "
                     "heard by every participant listed.]")
    return note + "\n" + "\n".join(lines)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
