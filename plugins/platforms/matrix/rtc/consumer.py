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
The environment is an allowlist, and the consumer runs under ``MATRIX_RTC_CONSUMER_SANDBOX`` (a bubblewrap
binary) with the Hermes home and other credential directories hidden behind empty tmpfs mounts
(``MATRIX_RTC_CONSUMER_SANDBOX_RO`` re-exposes directories under ``<hermes home>/tools/`` read-only, such as
the interpreter a consumer venv links to). Without a sandbox nothing is launched unless the operator
explicitly sets ``MATRIX_RTC_CONSUMER_UNSANDBOXED=1``.
Every send has a deadline: a consumer that stops reading is killed instead of stalling the gateway.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import socket
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Sequence

logger = logging.getLogger(__name__)

FD_ENV = "HERMES_RTC_FD"
MAX_LINE = 1 << 20
SEND_TIMEOUT_S = 5.0
ENV_ALLOWLIST = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "TZ", "TMPDIR", "LD_LIBRARY_PATH",
                           "TALK_CODEX_BINARY", "TALK_LIVE_AUTH"})
# Hidden (empty tmpfs) inside the sandbox; ~/.codex stays visible: the Codex CLI's own login is what the
# GPT-Live consumer is allowed to use.
HIDDEN_DIRS = (".hermes", ".ssh", ".gnupg", ".claude", ".config", ".password-store", ".local/share/keyrings",
               ".mozilla", ".docker", ".aws", ".kube", ".netrc")


class ConsumerTimeout(RuntimeError):
    """The consumer did not read its channel in time; it has been killed."""


def scrubbed_env(extra: Optional[dict[str, str]] = None, allow: Sequence[str] = ()) -> dict[str, str]:
    """Only allowlisted variables (plus operator-named ``allow``) reach the consumer: a denylist would
    leak SSH agent sockets, D-Bus addresses, cloud credential files and the like."""
    names = ENV_ALLOWLIST | {n for n in allow if n and not n.startswith("MATRIX_")}
    env = {k: v for k, v in os.environ.items() if k in names}
    env.update(extra or {})
    return env


def sandbox_argv(sandbox: str, argv: Sequence[str], hermes_home: Optional[str] = None,
                 read_only: Sequence[str] = ()) -> list[str]:
    """Wrap ``argv`` in bubblewrap: the same filesystem, with credential directories masked.

    ``read_only`` re-exposes directories strictly under ``<hermes_home>/tools/`` read-only (e.g. the
    Hermes-managed Python a consumer venv links to). Files, the tools directory itself and anything else
    (``.env``, ``profiles/``, auth stores) are refused. Masked directories are hidden by their resolved path,
    so a symlinked credential directory is still covered."""
    home = Path.home()
    hidden = {str((home / d).resolve()) for d in HIDDEN_DIRS if (home / d).is_dir()}
    if hermes_home and Path(hermes_home).is_dir():
        hidden.add(str(Path(hermes_home).resolve()))
    tools = Path(hermes_home).resolve() / "tools" if hermes_home else None
    exposed = []
    for raw in read_only:
        path = Path(raw).resolve()
        if tools is None or not path.is_dir() or path == tools or not path.is_relative_to(tools):
            raise ValueError(f"only directories under the Hermes tools directory can be re-exposed: {path}")
        exposed.append(str(path))
    args = [sandbox, "--dev-bind", "/", "/", "--die-with-parent", "--unshare-ipc"]
    for path in sorted(hidden):
        args += ["--tmpfs", path]
    for path in exposed:  # after the tmpfs mounts, so they land inside them
        args += ["--ro-bind", path, path]
    return args + ["--", *argv]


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


async def launch_subprocess(argv: Sequence[str], *, cwd: Optional[str] = None, env: Optional[dict[str, str]] = None,
                            allow_env: Sequence[str] = (), sandbox: str = "",
                            hermes_home: Optional[str] = None, read_only: Sequence[str] = (),
                            unsandboxed: bool = False) -> ConsumerSession:
    """Start ``argv`` for one call with a private socketpair end on ``$HERMES_RTC_FD``.

    Fails closed: without ``sandbox`` the caller must pass ``unsandboxed=True`` explicitly."""
    if not argv:
        raise ValueError("no MatrixRTC consumer command configured")
    if not sandbox and not unsandboxed:
        raise ValueError("refusing to launch a voice consumer without a sandbox")
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        command = sandbox_argv(sandbox, argv, hermes_home, read_only) if sandbox else list(argv)
        child_env = scrubbed_env({FD_ENV: str(theirs.fileno()), **(env or {})}, allow_env)
        process = await asyncio.create_subprocess_exec(
            *command, cwd=cwd, env=child_env, pass_fds=(theirs.fileno(),), stdin=asyncio.subprocess.DEVNULL,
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
