"""Non-FHS hosts (Guix/NixOS): a staged glibc binary whose ELF loader is missing is relocated onto the host loader at stage
time - for uv AND Python (whose verify() does not exec-probe) - and only on a native glibc Linux target."""

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from pm import loader_relocate as lr
from pm.packages import Python, Uv

pytestmark = pytest.mark.platforms("posix")


def _elf(path: Path, interpreter: str | None) -> Path:
    """Minimal ELF64 little-endian file whose only program header is PT_INTERP=interpreter (None: no header)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ident = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    data = (interpreter.encode() + b"\0") if interpreter else b""
    phoff = 64
    header = ident + struct.pack("<HHIQQQIHHHHHH", 2, 0x3E, 1, 0, phoff, 0, 0, 64, 56, 1 if data else 0, 64, 0, 0)
    ph = struct.pack("<IIQQQQQQ", 3, 4, phoff + 56, 0, 0, len(data), len(data), 1) if data else b""
    path.write_bytes(header + ph + data)
    path.chmod(0o755)
    return path


def test_relocation_is_a_noop_when_every_interpreter_exists(tmp_path, monkeypatch):
    present = tmp_path / "ld.so"
    present.write_text("")
    _elf(tmp_path / "tree" / "bin" / "tool", str(present))
    monkeypatch.setattr(lr.subprocess, "run", lambda *a, **k: pytest.fail("patchelf must not run on an FHS-style host"))
    assert lr.relocate_staged_binaries(tmp_path / "tree") == 0


def test_missing_loader_is_patched_with_the_host_loader_and_force_rpath(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    broken = _elf(tree / "bin" / "python3.14", "/lib64/ld-linux-x86-64.so.2")
    _elf(tree / "lib" / "ext.so", None)
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="$ORIGIN/../lib\n" if "--print-rpath" in argv else "", stderr="")

    monkeypatch.setattr(lr, "host_loader", lambda: ("/host/lib/ld.so", ["/host/lib", "/host/profile/lib"]))
    monkeypatch.setattr(lr.shutil, "which", lambda name: "/usr/bin/patchelf")
    monkeypatch.setattr(lr.subprocess, "run", run)
    assert lr.relocate_staged_binaries(tree) == 1
    patches = [c for c in calls if "--print-rpath" not in c]
    # Two passes, rpath first: one combined call breaks binaries that have no rpath of their own (Node).
    assert [c[1:-1] for c in patches] == [["--force-rpath", "--set-rpath", "$ORIGIN/../lib:/host/lib:/host/profile/lib"],
                                          ["--set-interpreter", "/host/lib/ld.so"]]  # the rpath keeps the original
    assert all(c[-1] == str(broken) for c in patches)


def test_relocation_that_cannot_complete_raises_and_leaves_the_tree_untouched(tmp_path, monkeypatch):
    broken = _elf(tmp_path / "tree" / "uv", "/lib64/ld-linux-x86-64.so.2")
    before = broken.read_bytes()
    monkeypatch.setattr(lr, "host_loader", lambda: ("/host/ld.so", ["/host"]))
    monkeypatch.setattr(lr.shutil, "which", lambda name: None)
    with pytest.raises(lr.LoaderRelocationError, match="patchelf"):
        lr.relocate_staged_binaries(tmp_path / "tree")
    monkeypatch.setattr(lr, "host_loader", lambda: None)
    with pytest.raises(lr.LoaderRelocationError, match="no loader"):
        lr.relocate_staged_binaries(tmp_path / "tree")
    monkeypatch.setattr(lr, "host_loader", lambda: ("/host/ld.so", ["/host"]))
    monkeypatch.setattr(lr.shutil, "which", lambda name: "/usr/bin/patchelf")

    def failing(argv, **kw):
        if "--print-rpath" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        raise subprocess.CalledProcessError(1, argv, stderr="boom")

    monkeypatch.setattr(lr.subprocess, "run", failing)
    with pytest.raises(lr.LoaderRelocationError, match="patchelf failed"):
        lr.relocate_staged_binaries(tmp_path / "tree")
    assert broken.read_bytes() == before


@pytest.mark.parametrize("native,target", [
    ("linux-x64", "linux-arm64"),            # cross-target stage
    ("linux-x64-musl", "linux-x64-musl"),    # musl: static, no glibc loader
    ("linux-arm64-bionic", "linux-arm64-bionic"),
    ("darwin-arm64", "darwin-arm64"),
    ("win32-x64", "win32-x64"),
])
def test_stage_never_relocates_cross_target_or_non_glibc_linux(native, target, tmp_path, monkeypatch):
    monkeypatch.setattr("pm.packages.current_target", lambda: native)
    monkeypatch.setattr("pm.loader_relocate.relocate_staged_binaries", lambda staged: pytest.fail("must not relocate"))
    (tmp_path / "tree").mkdir()
    Uv().stage(object(), tmp_path / "tree", "1.0", target)


@pytest.mark.skipif(shutil.which("patchelf") is None, reason="needs patchelf")
def test_real_patchelf_makes_a_binary_with_a_missing_loader_runnable(tmp_path):
    """End to end with the real tool: copy a real dynamic binary, break its interpreter, relocate it, run it."""
    host = lr.host_loader()
    if host is None:
        pytest.skip("the test process has no borrowable loader")
    source = Path(shutil.which("true") or "/bin/true").resolve()
    if lr.read_interpreter(source) is None:
        pytest.skip("host true is not a dynamic ELF64")
    target = tmp_path / "tree" / "bin" / "tool"
    target.parent.mkdir(parents=True)
    shutil.copy2(source, target)
    target.chmod(target.stat().st_mode | 0o200)
    subprocess.run([shutil.which("patchelf"), "--set-interpreter", "/lib64/does-not-exist.so.2", str(target)], check=True)
    assert lr.read_interpreter(target) == "/lib64/does-not-exist.so.2"
    assert lr.relocate_staged_binaries(tmp_path / "tree") == 1
    assert lr.read_interpreter(target) == host[0]
    assert subprocess.run([str(target)], capture_output=True).returncode == 0
