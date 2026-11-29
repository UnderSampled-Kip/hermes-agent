"""``platform-send`` control verb: send through this gateway's live adapter for another process.

Matrix allows one client per device: a second Olm machine on the gateway's crypto store forks its Olm
sessions (``plugins.platforms.matrix.adapter_crypto``), so ``hermes send`` outside the gateway hands the
message here instead of connecting.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

# A slow homeserver, not a hung one: the adapter caps each event at 45s.
_SEND_TIMEOUT_SECONDS = 75.0


def platform_send_verb(runner, loop: asyncio.AbstractEventLoop) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Runs on the socket executor thread, so the send is marshalled onto the adapter's loop."""

    def handler(params: dict[str, Any]) -> dict[str, Any]:
        from gateway.config import Platform
        from gateway.outbound.senders import _error, _matrix_send_core

        if params.get("platform") != "matrix":
            return {"handled": False, "reason": "unsupported_platform"}
        adapter = runner._authorization_adapter(Platform.MATRIX, params.get("profile"))
        if adapter is None or not adapter.is_connected:
            return {"handled": False, "reason": "adapter_unavailable"}
        thread_id = params.get("thread_id")
        media_files = [(path, voice) for path, voice in params.get("media_files") or []]
        send = _matrix_send_core(adapter, params.get("chat_id"), params.get("message") or "", media_files,
                                 {"thread_id": thread_id} if thread_id else None)
        future = asyncio.run_coroutine_threadsafe(send, loop)
        try:
            return {"handled": True, "result": future.result(timeout=_SEND_TIMEOUT_SECONDS)}
        except TimeoutError:
            future.cancel()
            return {"handled": True, "result": _error("Matrix send timed out; it may still have been delivered")}
        except Exception as exc:
            return {"handled": True, "result": _error(f"Matrix send failed: {exc}")}

    return handler
