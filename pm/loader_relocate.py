"""Relocate a freshly staged glibc binary onto the host's own dynamic loader (non-FHS hosts such as Guix or NixOS).

Official Linux artifacts name ``/lib64/ld-linux-*.so.2`` as their ELF program interpreter. Where that file does not exist
the binary cannot start ("required file not found"). ``BinaryPackage.stage`` calls :func:`relocate_staged_binaries` on the
STAGED tree before verification and publication, for every binary package (including those whose verify() does not
exec-probe, such as Python): the archive's sha256 was already verified, the normal verify() runs afterwards, and PM
publishes and digest-records the relocated bytes through its usual path. It is a no-op when every staged interpreter
exists, so FHS hosts are unaffected; the caller never invokes it for cross-target, musl or bionic stages.

The replacement loader and library path are taken from the process running PM, which by construction can start on this
host: its own PT_INTERP and DT_RPATH/RUNPATH (non-``$ORIGIN`` entries). No distro paths are hard-coded. ``patchelf`` must
be on PATH; without it the install fails with an actionable error instead of publishing an unusable entry.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Optional

_PT_INTERP = 3


def read_interpreter(path: Path) -> Optional[str]:
    """PT_INTERP of a little-endian ELF64 file, or None (not ELF, static, unreadable, other layout)."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(64)
            if len(head) < 64 or head[:4] != b"\x7fELF" or head[4] != 2 or head[5] != 1:
                return None
            phoff, = struct.unpack_from("<Q", head, 32)
            phentsize, phnum = struct.unpack_from("<HH", head, 54)
            for index in range(min(phnum, 64)):
                handle.seek(phoff + index * phentsize)
                entry = handle.read(56)
                if len(entry) < 56:
                    return None
                p_type, _flags, offset, _va, _pa, filesz = struct.unpack_from("<IIQQQQ", entry)
                if p_type == _PT_INTERP and 0 < filesz <= 4096:
                    handle.seek(offset)
                    return handle.read(filesz).split(b"\0", 1)[0].decode("utf-8", "replace") or None
    except (OSError, struct.error):
        return None
    return None


def _host_process_binary() -> Optional[Path]:
    for candidate in (Path("/proc/self/exe"), Path(sys.executable)):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file():
            return resolved
    return None


def _print_rpath(patchelf: str, path: Path) -> str:
    try:
        return subprocess.run([patchelf, "--print-rpath", str(path)], capture_output=True, text=True, timeout=30,
                              check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def host_loader() -> Optional[tuple[str, list[str]]]:
    """(loader, library dirs) of the running process's own interpreter, or None when it has none (static/musl)."""
    exe = _host_process_binary()
    interpreter = read_interpreter(exe) if exe else None
    if not interpreter or not os.path.isfile(interpreter):
        return None
    dirs = [str(Path(interpreter).parent)]
    patchelf = shutil.which("patchelf")
    if patchelf:
        for entry in _print_rpath(patchelf, exe).split(":"):
            if entry and "$ORIGIN" not in entry and os.path.isdir(entry) and entry not in dirs:
                dirs.append(entry)
    return interpreter, dirs


def _broken_binaries(root: Path) -> list[Path]:
    broken = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            interpreter = read_interpreter(path)
            if interpreter and not os.path.exists(interpreter):
                broken.append(path)
    return broken


class LoaderRelocationError(RuntimeError):
    """A staged binary needs the host loader but PM could not relocate it (the entry must not be published)."""


def loader_missing_reason(binary: Path) -> str:
    """'' unless ``binary`` is an ELF whose program interpreter does not exist on this host (read-only evidence)."""
    interpreter = read_interpreter(binary)
    if interpreter and not os.path.exists(interpreter):
        return f"{binary.name} needs the ELF loader {interpreter}, which this host does not provide"
    return ""


def relocate_staged_binaries(staged: Path) -> int:
    """Point every staged ELF whose interpreter is missing at the host loader; returns how many were patched.

    Returns 0 and touches nothing when every interpreter exists. Raises :class:`LoaderRelocationError` when a binary needs
    relocation and it cannot be completed (no borrowable host loader, no patchelf, patchelf failure): a partly relocated
    tree must never be published."""
    broken = _broken_binaries(staged)
    if not broken:
        return 0
    host = host_loader()
    if host is None:
        raise LoaderRelocationError("this host has no loader PM can borrow (the PM process itself has no usable PT_INTERP)")
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        raise LoaderRelocationError("patchelf is not on PATH; it relocates a staged binary's missing ELF loader onto this host's")
    loader, libdirs = host
    for path in broken:
        original = _print_rpath(patchelf, path)
        rpath = ":".join([*([original] if original else []), *libdirs])
        try:
            # --force-rpath: DT_RPATH also governs the libraries those libraries load (RUNPATH does not).
            # Two passes, rpath first: setting both in one call leaves the official Node build (which has no
            # DT_RPATH of its own) segfaulting at start, and --no-sort instead corrupts Python's PT_INTERP.
            for change in (["--force-rpath", "--set-rpath", rpath], ["--set-interpreter", loader]):
                subprocess.run([patchelf, *change, str(path)], capture_output=True, text=True, timeout=60, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise LoaderRelocationError(f"patchelf failed on {path.name}: {getattr(exc, 'stderr', None) or exc}") from exc
    return len(broken)
