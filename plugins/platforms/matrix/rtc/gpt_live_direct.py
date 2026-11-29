"""GPT-Live direct (``voice_backend`` ``gpt-live-direct``): the voice model's session, opened by the gateway itself
with Hermes's own openai-codex login.

The control plane lives here, in the gateway, so the subscription credential never leaves it: the consumer (media
only) makes a WebRTC offer, this creates the call and answers it, then holds the call's sideband for events and
context. Reference: openai/codex ``codex-api`` realtime call + "frameless bidi" (V3) sideband protocol.

  create call   POST {codex base}/realtime/calls?intent=quicksilver&architecture=avas  {"sdp", "session"} -> SDP
                answer; the call id from ``Location``. Headers: Hermes's Codex identity and account headers
                (``codex_cloudflare_headers``), the bearer, ``openai-alpha: quicksilver=v2``, ``x-session-id``.
  sideband      wss://api.openai.com/v1/live/<call id>, same headers.

The interface concepts map onto V3 events: ``commentary`` -> ``delegation.context.append`` on the ``commentary``
channel (the model voices it in its own words); ``thinking`` -> ``delegation.context.append`` /
``session.context.append`` with no channel (quiet); ``instructions_append`` -> ``session.update`` with the
session's instructions extended; startup history -> the session's ``initial_items``. V3 has no cancel event.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncIterator, Callable, Optional, Sequence

from .voice_backend import Unsupported

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-live-1.1-codex"
SIDEBAND_URL = "wss://api.openai.com/v1/live/{call_id}"
CONTEXT_CHUNK_BYTES = 500
MAX_INITIAL_ITEMS = 128


class DirectLiveError(RuntimeError):
    """The call could not be created or kept (never carries a credential or a header)."""


def _chunks(text: str) -> list[str]:
    """``text`` in pieces of at most ``CONTEXT_CHUNK_BYTES`` UTF-8 bytes, split on character boundaries."""
    out, current, size = [], [], 0
    for ch in text:
        n = len(ch.encode())
        if size + n > CONTEXT_CHUNK_BYTES and current:
            out.append("".join(current))
            current, size = [], 0
        current.append(ch)
        size += n
    if current:
        out.append("".join(current))
    return out or [""]


def _content(text: str) -> list[dict]:
    return [{"type": "input_text", "text": text}]


def session_json(instructions: str, history: Sequence[dict] = (), model: str = DEFAULT_MODEL) -> dict:
    """The V3 session: instructions, client delegation, startup history as ``initial_items`` (role-typed messages)."""
    session: dict[str, Any] = {"model": model, "instructions": instructions, "delegation": {"type": "client"}}
    items = [{"type": "message", "role": m["role"],
              "content": [{"type": "output_text" if m["role"] == "assistant" else "input_text", "text": m["text"]}]}
             for m in history if m.get("role") in {"user", "assistant", "developer"} and m.get("text")]
    if items:
        session["initial_items"] = items[-MAX_INITIAL_ITEMS:]
    return session


def _call_id(location: str) -> str:
    for segment in reversed(location.split("?", 1)[0].split("/")):
        if (segment.startswith("rtc_") and len(segment) > 4) or (len(segment) == 36 and segment.count("-") == 4):
            return segment
    return ""


def _hermes_codex_credentials() -> dict:
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials
    return resolve_codex_runtime_credentials()


def normalize(event: dict) -> Optional[dict]:
    """A V3 sideband event as the interface's event, or None (audio rides the WebRTC track)."""
    kind = event.get("type")
    if kind in {"session.started", "session.updated"}:
        return {"type": "started"}
    if kind == "turn.done":
        turn = event.get("turn") if isinstance(event.get("turn"), dict) else {}
        if turn.get("role") in {"user", "assistant"} and isinstance(turn.get("transcript"), str) and turn["transcript"].strip():
            return {"type": "transcript", "role": turn["role"], "text": turn["transcript"].strip(),
                    "id": str(turn.get("id") or "")}
        return None
    if kind == "delegation.created":
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        if item.get("type") != "delegation" or item.get("target") != "client" or not item.get("id"):
            return None
        text = "".join(c.get("text", "") for c in item.get("content") or () if isinstance(c, dict)
                       and c.get("type") == "input_text" and isinstance(c.get("text"), str))
        return {"type": "delegation", "id": str(item["id"]), "text": text}
    if kind == "error":
        error = event.get("error") if isinstance(event.get("error"), dict) else {}
        return {"type": "error", "message": str(error.get("message") or error.get("type") or "error")[:300]}
    if kind == "session.closed":
        return {"type": "closed"}
    return None


class DirectGptLive:
    """One call. ``http_factory`` makes an aiohttp-style client session; ``credentials`` returns Hermes's openai-codex
    runtime credential (``api_key``, ``base_url``). Both are injectable for tests."""

    def __init__(self, *, http_factory: Optional[Callable[[], Any]] = None,
                 credentials: Callable[[], dict] = _hermes_codex_credentials, model: str = DEFAULT_MODEL):
        self._http_factory, self._credentials, self.model = http_factory, credentials, model
        self._http: Any = None
        self._ws: Any = None
        self._headers: dict[str, str] = {}
        self.call_id = ""
        self.instructions = ""

    async def _client(self) -> Any:
        if self._http is None:
            if self._http_factory is None:
                import aiohttp
                self._http_factory = aiohttp.ClientSession
            self._http = self._http_factory()
        return self._http

    async def create_call(self, offer_sdp: str, instructions: str, history: Sequence[dict] = ()) -> str:
        """Create the call for the consumer's WebRTC ``offer_sdp``; returns the SDP answer."""
        from agent.codex_headers import codex_cloudflare_headers
        creds = await asyncio.to_thread(self._credentials)
        token, base = str(creds.get("api_key") or ""), str(creds.get("base_url") or "").rstrip("/")
        if not token or not base:
            raise DirectLiveError("no openai-codex login in Hermes")
        self._headers = {**codex_cloudflare_headers(token, base_url=base), "Authorization": f"Bearer {token}",
                         "openai-alpha": "quicksilver=v2", "x-session-id": str(uuid.uuid4())}
        self.instructions = instructions
        http = await self._client()
        body = {"sdp": offer_sdp, "session": session_json(instructions, history, self.model)}
        async with http.post(f"{base}/realtime/calls?intent=quicksilver&architecture=avas", json=body,
                             headers=self._headers) as resp:
            text = await resp.text()
            if resp.status >= 300:
                detail = ""
                try:
                    detail = str((json.loads(text).get("error") or {}).get("type") or "")
                except Exception:
                    pass
                raise DirectLiveError(f"call refused (HTTP {resp.status}{': ' + detail if detail else ''})")
            self.call_id = _call_id(str(resp.headers.get("Location") or ""))
        if not self.call_id or not text.strip():
            raise DirectLiveError("call answer without SDP or call id")
        return text

    async def connect_sideband(self) -> None:
        http = await self._client()
        self._ws = await http.ws_connect(SIDEBAND_URL.format(call_id=self.call_id), headers=self._headers)

    async def events(self) -> AsyncIterator[dict]:
        async for message in self._ws:
            data = getattr(message, "data", message)
            if not isinstance(data, str):
                continue
            try:
                event = normalize(json.loads(data))
            except ValueError:
                continue
            if event is not None:
                yield event

    async def _send(self, event: dict) -> None:
        await self._ws.send_str(json.dumps(event, ensure_ascii=False))

    async def commentary(self, delegation_id: str, text: str) -> None:
        for chunk in _chunks(text):
            await self._send({"type": "delegation.context.append", "delegation_item_id": delegation_id,
                              "channel": "commentary", "content": _content(chunk)})

    async def thinking(self, text: str, delegation_id: Optional[str] = None) -> None:
        for chunk in _chunks(text):
            if delegation_id is not None:
                await self._send({"type": "delegation.context.append", "delegation_item_id": delegation_id,
                                  "content": _content(chunk)})
            else:
                await self._send({"type": "session.context.append", "content": _content(chunk)})

    async def instructions_append(self, text: str) -> None:
        self.instructions = f"{self.instructions}\n\n{text}" if self.instructions else text
        await self._send({"type": "session.update", "session": {"instructions": self.instructions,
                                                                  "delegation": {"type": "client"}}})

    async def cancel(self) -> None:
        raise Unsupported("V3 has no cancel event")

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._send({"type": "session.close"})
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._http is not None:
            try:
                await self._http.close()
            except Exception:
                pass
            self._http = None
        self._headers = {}
