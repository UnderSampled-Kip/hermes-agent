"""Hand an accepted MatrixRTC call to a voice consumer without exposing the Matrix identity.

A consumer is a separate process started for exactly one call. It receives one end of a private
``socketpair`` (inherited file descriptor, no listening socket, so nothing else on the machine can
ask for this call's credentials) and speaks newline-delimited JSON:

gateway -> consumer
  ``connect``   LiveKit URL, the scoped join JWT, our participant identity, E2EE parameters, our
                media key and every verified remote media key known so far.
  ``key``       a verified remote media key (new member or rotation).
  ``own_key``   our media key after a rotation (switch to it for sending).
  ``members``   current remote participant identities.
  ``reply``     text Hermes produced for the call's room while the call is up (speak it).
  ``hangup``    leave now.
consumer -> gateway
  ``ready`` / ``connected`` / ``delegate`` (spoken request: text + recent transcript) /
  ``hangup`` (the consumer ended the call) / ``error``.

Never sent: the Matrix access token, device keys or crypto store, the OpenID token, SFU API secrets.
The process gets a scrubbed environment (no ``MATRIX_*`` or token-shaped variables).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import socket
from typing import Any, AsyncIterator, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

FD_ENV = "HERMES_RTC_FD"
MAX_LINE = 1 << 20
_SECRET_ENV = re.compile(r"(TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY|RECOVERY|PRIVATE)", re.I)


def scrubbed_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MATRIX_") and not _SECRET_ENV.search(k)}
    env.update(extra or {})
    return env


class ConsumerSession:
    """The gateway's end of one call's consumer channel."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 process: Optional[asyncio.subprocess.Process] = None):
        self._reader, self._writer, self._process = reader, writer, process
        self._closed = False

    @property
    def pid(self) -> Optional[int]:
        return self._process.pid if self._process else None

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            return
        self._writer.write((json.dumps(message, separators=(",", ":")) + "\n").encode())
        await self._writer.drain()

    async def messages(self) -> AsyncIterator[dict[str, Any]]:
        while not self._closed:
            try:
                line = await self._reader.readline()
            except (ConnectionError, ValueError):
                return
            if not line:
                return
            try:
                message = json.loads(line)
            except ValueError:
                logger.warning("Matrix RTC: consumer sent a malformed line; ignoring")
                continue
            if isinstance(message, dict) and isinstance(message.get("type"), str):
                yield message

    async def close(self, *, grace_s: float = 5.0) -> Optional[int]:
        """Ask the consumer to hang up, then make sure it is gone. Returns its exit code."""
        if not self._closed:
            with contextlib.suppress(Exception):
                await self.send({"type": "hangup"})
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()
            await asyncio.wait_for(self._writer.wait_closed(), 2)
        if self._process is None:
            return None
        try:
            return await asyncio.wait_for(self._process.wait(), grace_s)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal.SIGTERM)
            try:
                return await asyncio.wait_for(self._process.wait(), 3)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self._process.pid, signal.SIGKILL)
                return await self._process.wait()


Launcher = Callable[[], "asyncio.Future[ConsumerSession]"]


async def launch_subprocess(argv: Sequence[str], *, cwd: Optional[str] = None,
                            env: Optional[dict[str, str]] = None) -> ConsumerSession:
    """Start ``argv`` for one call with a private socketpair end on ``$HERMES_RTC_FD``."""
    if not argv:
        raise ValueError("no MatrixRTC consumer command configured")
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        child_env = scrubbed_env({FD_ENV: str(theirs.fileno()), **(env or {})})
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=child_env, pass_fds=(theirs.fileno(),), stdin=asyncio.subprocess.DEVNULL,
            start_new_session=True)
    except BaseException:
        ours.close()
        raise
    finally:
        theirs.close()
    reader, writer = await asyncio.open_unix_connection(sock=ours, limit=MAX_LINE)
    return ConsumerSession(reader, writer, process)


async def in_process_pair() -> tuple[ConsumerSession, tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
    """A gateway session plus the consumer end, for in-process consumers and tests."""
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    ra, wa = await asyncio.open_unix_connection(sock=a, limit=MAX_LINE)
    rb, wb = await asyncio.open_unix_connection(sock=b, limit=MAX_LINE)
    return ConsumerSession(ra, wa), (rb, wb)
