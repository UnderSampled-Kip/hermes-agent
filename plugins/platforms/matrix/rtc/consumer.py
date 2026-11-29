"""Hand an accepted MatrixRTC call to a voice consumer without exposing the Matrix identity.

A consumer is a separate process started for exactly one call. It receives one end of a private
``socketpair`` (inherited file descriptor, no listening socket, so nothing else on the machine can
ask for this call's credentials) and speaks newline-delimited JSON:

gateway -> consumer
  ``connect``   LiveKit URL, the scoped join JWT, our participant identity, E2EE parameters, our
                media key and every verified remote media key known so far.
  ``key``       a verified remote media key (new member or rotation).
  ``own_key``   our media key after a rotation (switch to it for sending).
  ``members``   remote participant identities whose audio may be consumed (the call's peer only).
  ``reply`` / ``turn_done``  Hermes's progress and final answer for a spoken request.
  ``hangup``    leave now.
consumer -> gateway
  ``ready`` / ``connected`` / ``delegate`` (spoken request: text + recent transcript) /
  ``hangup`` (the consumer ended the call) / ``error``.

Never sent: the Matrix access token, device keys or crypto store, the OpenID token, SFU API secrets.
The consumer is an ordinary process with the same privileges as the text agent; its environment is
Hermes's standard non-terminal child environment (``hermes_subprocess_env``), which strips bot and
Hermes-internal secrets such as the Matrix access token. Every send has a deadline: a consumer that
stops reading is killed instead of stalling the gateway.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
from typing import Any, AsyncIterator, Optional, Sequence

logger = logging.getLogger(__name__)

FD_ENV = "HERMES_RTC_FD"
MAX_LINE = 1 << 20
SEND_TIMEOUT_S = 5.0
class ConsumerTimeout(RuntimeError):
    """The consumer did not read its channel in time; it has been killed."""


def child_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    """The consumer's environment: Hermes's default for non-terminal children that need provider logins."""
    from tools.environments.local import hermes_subprocess_env
    env = hermes_subprocess_env(inherit_credentials=True)
    env.update(extra or {})
    return env


class ConsumerSession:
    """The gateway's end of one call's consumer channel."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 process: Optional[asyncio.subprocess.Process] = None):
        self._reader, self._writer, self._process = reader, writer, process
        self._closed = False
        self._write_lock = asyncio.Lock()

    @property
    def pid(self) -> Optional[int]:
        return self._process.pid if self._process else None

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            return
        data = (json.dumps(message, separators=(",", ":")) + "\n").encode()
        try:
            async with asyncio.timeout(SEND_TIMEOUT_S):
                async with self._write_lock:
                    self._writer.write(data)
                    await self._writer.drain()
        except TimeoutError:
            logger.warning("Matrix RTC: consumer stopped reading its channel; killing it")
            await self._kill()
            raise ConsumerTimeout("voice consumer did not read its channel in time") from None
        except (ConnectionError, RuntimeError):
            self._closed = True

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
        """Ask the consumer to hang up, give it ``grace_s``, then make sure its whole process group is gone."""
        if not self._closed:
            with contextlib.suppress(Exception):
                async with asyncio.timeout(1.0):
                    async with self._write_lock:
                        self._writer.write(b'{"type":"hangup"}\n')
                        await self._writer.drain()
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()
        if self._process is None:
            return None
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._process.wait(), grace_s)
        return await self._kill()

    async def _kill(self) -> Optional[int]:
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()
        if self._process is None:
            return None
        for sig in (signal.SIGTERM, signal.SIGKILL):  # always: children (e.g. codex app-server) share the group
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._process.pid, sig)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._process.wait(), 2)
            await asyncio.sleep(0.1 if sig == signal.SIGTERM else 0)
        return self._process.returncode


async def launch_subprocess(argv: Sequence[str], *, cwd: Optional[str] = None,
                            env: Optional[dict[str, str]] = None) -> ConsumerSession:
    """Start ``argv`` for one call with a private socketpair end on ``$HERMES_RTC_FD``."""
    if not argv:
        raise ValueError("no MatrixRTC consumer command configured")
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=child_env({FD_ENV: str(theirs.fileno()), **(env or {})}), pass_fds=(theirs.fileno(),), stdin=asyncio.subprocess.DEVNULL,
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
