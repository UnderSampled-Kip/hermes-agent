"""Matrix E2EE crypto state-store shim handed to mautrix's OlmMachine."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Long enough for a one-shot sender to finish; short enough that a send refused by a live gateway
# fails promptly.
_STORE_CLAIM_WAIT_SECONDS = 10.0
_STORE_CLAIM_POLL_SECONDS = 0.25


async def claim_crypto_store(db_path: "str | os.PathLike[str]", *, wait: Optional[float] = None) -> Optional[Any]:
    """Claim one crypto.db for this client, or None when another client holds it (or it can't be locked).

    An OlmMachine keeps Olm sessions in memory and ratchets them there, so a second machine on the same
    store re-uses message keys the peer has already consumed. The peer rejects that to-device message
    (BAD_MESSAGE_MAC); when it carried a room key, every event in that Megolm session stays
    undecryptable. A connect also rotates outbound sessions (the full-state sync reads as membership
    changes), so the gateway's next send is exactly such a room key.

    The returned handle holds the claim until :func:`release_crypto_store` or process death. flock
    rather than a scoped PID lock: a sandboxed sender can't see the gateway's PID and would call it
    stale. Resolved so a store symlinked between profiles has one lock.
    """
    from gateway.status import _try_acquire_file_lock

    lock_path = Path(db_path).resolve()
    lock_path = lock_path.with_name(f"{lock_path.name}.owner.lock")
    deadline = time.monotonic() + (_STORE_CLAIM_WAIT_SECONDS if wait is None else wait)
    try:
        handle = open(lock_path, "a+", encoding="utf-8")
    except OSError as exc:
        logger.warning("Matrix: cannot open crypto store lock %s: %s", lock_path, exc)
        return None
    while not _try_acquire_file_lock(handle):
        if time.monotonic() >= deadline:
            handle.close()
            return None
        await asyncio.sleep(_STORE_CLAIM_POLL_SECONDS)
    return handle


def release_crypto_store(claim: Any) -> None:
    from gateway.status import _release_file_lock

    _release_file_lock(claim)
    claim.close()


class _CryptoStateStore:
    """StateStore shim for OlmMachine (MemoryStateStore lacks is_encrypted/get_encryption_info/
    find_shared_rooms); falls back to a homeserver state query when the store has no info."""

    def __init__(self, client_state_store: Any, joined_rooms: set, client=None):
        self._ss = client_state_store
        self._joined_rooms = joined_rooms
        self._client = client
        # MemoryStateStore has no set_encryption_info, so cache homeserver answers here.
        self._enc_info_cache: dict = {}

    async def is_encrypted(self, room_id: str) -> bool:
        return (await self.get_encryption_info(room_id)) is not None

    async def get_encryption_info(self, room_id: str):
        info = await self._ss.get_encryption_info(room_id) if hasattr(self._ss, "get_encryption_info") else None
        if info is not None:
            return info
        if room_id in self._enc_info_cache:
            return self._enc_info_cache[room_id]
        if self._client is None:
            return None
        try:
            from mautrix.types import EventType as _ET, RoomEncryptionStateEventContent as _Enc, RoomID as _RID
            raw = await self._client.get_state_event(_RID(room_id), _ET.ROOM_ENCRYPTION)
        except Exception as exc:
            logger.debug("Matrix: homeserver encryption-info query failed for %s: %s", room_id, exc)
            return None
        if not raw:
            return None
        content = raw if isinstance(raw, _Enc) else _Enc.deserialize(
            raw.serialize() if hasattr(raw, "serialize") else raw)
        if hasattr(self._ss, "set_encryption_info"):
            with suppress(Exception):
                await self._ss.set_encryption_info(_RID(room_id), content)
        self._enc_info_cache[room_id] = content
        return content

    async def find_shared_rooms(self, user_id: str) -> list:
        return list(self._joined_rooms)  # all joined rooms: correct for a single-user bot
