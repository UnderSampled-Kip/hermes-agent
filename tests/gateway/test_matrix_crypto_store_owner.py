"""One Olm machine per crypto.db.

OlmMachine keeps Olm sessions in memory and ratchets them there, so a second machine on the same
store (``hermes send`` beside a running gateway) re-uses message keys the peer already consumed. The
peer rejects that to-device message with BAD_MESSAGE_MAC, and when it carried a room key every event
in the Megolm session stays undecryptable ("Waiting for this message"). Only a store-wide owner
prevents it, so these tests drive the real connect step and a real second process.
"""
import asyncio
import os
import signal
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("mautrix.crypto")
pytest.importorskip("aiosqlite")

from gateway.config import PlatformConfig
from plugins.platforms.matrix import adapter as matrix_adapter


class _FakeOlmMachine:
    built = 0

    def __init__(self, client, store, state):
        type(self).built += 1

    async def load(self):
        pass

    async def share_keys(self):
        pass


def _make_adapter(store_dir, *, encryption="required") -> matrix_adapter.MatrixAdapter:
    adapter = matrix_adapter.MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@bot:example.org", "encryption": encryption}))
    adapter._e2ee_mode = encryption
    adapter._encryption = True
    adapter._store_dir = store_dir
    adapter._verify_device_keys_on_server = AsyncMock(return_value=True)
    adapter._verify_or_bootstrap_cross_signing = AsyncMock()
    return adapter


def _client():
    return SimpleNamespace(device_id="DEVICE", crypto=None)


def _api():
    return SimpleNamespace(session=SimpleNamespace(close=AsyncMock()))


@pytest.fixture
def machines(monkeypatch):
    import mautrix.crypto
    _FakeOlmMachine.built = 0
    monkeypatch.setattr(mautrix.crypto, "OlmMachine", _FakeOlmMachine)
    monkeypatch.setattr(matrix_adapter, "_check_e2ee_deps", lambda: True)
    monkeypatch.setattr("plugins.platforms.matrix.adapter_crypto._STORE_CLAIM_WAIT_SECONDS", 0.0, raising=False)
    return _FakeOlmMachine


async def _connect(adapter):
    return await adapter._connect_setup_e2ee(_client(), _api(), MagicMock())


async def _stop(adapter):
    adapter._closing = True
    await adapter.disconnect()


def test_second_client_is_refused_before_it_opens_the_store(tmp_path, machines):
    async def scenario():
        owner, second = _make_adapter(tmp_path), _make_adapter(tmp_path)
        assert await _connect(owner) is True
        assert await _connect(second) is False
        assert machines.built == 1
        assert second._crypto_db is None
        assert "crypto store" in second.fatal_error_message
        await _stop(owner)
    asyncio.run(scenario())


def test_optional_mode_refuses_rather_than_going_unencrypted(tmp_path, machines):
    """A client without crypto would send plaintext into an encrypted room."""
    async def scenario():
        owner, second = _make_adapter(tmp_path), _make_adapter(tmp_path, encryption="optional")
        assert await _connect(owner) is True
        assert await _connect(second) is False
        assert second._encryption is True
        await _stop(owner)
    asyncio.run(scenario())


def test_disconnect_hands_the_store_to_the_next_client(tmp_path, machines):
    async def scenario():
        first = _make_adapter(tmp_path)
        assert await _connect(first) is True
        await _stop(first)
        assert await _connect(second := _make_adapter(tmp_path)) is True
        await _stop(second)
    asyncio.run(scenario())


def test_failed_e2ee_setup_releases_the_store(tmp_path, machines):
    async def scenario():
        failing = _make_adapter(tmp_path, encryption="optional")
        failing._verify_device_keys_on_server = AsyncMock(side_effect=RuntimeError("boom"))
        assert await _connect(failing) is True  # optional mode carries on without E2EE
        assert failing._encryption is False
        assert await _connect(next_client := _make_adapter(tmp_path)) is True
        await _stop(next_client)
    asyncio.run(scenario())


_HOLDER = textwrap.dedent("""
    import asyncio, sys, time
    from plugins.platforms.matrix.adapter_crypto import claim_crypto_store
    claim = asyncio.run(claim_crypto_store(sys.argv[1], wait=0))
    print("held" if claim else "refused", flush=True)
    time.sleep(60)
""")


def _spawn_holder(path):
    proc = subprocess.Popen([sys.executable, "-c", _HOLDER, str(path)], stdout=subprocess.PIPE, text=True,
                            cwd=os.getcwd())
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_claim_spans_processes_and_symlinks_and_dies_with_its_owner(tmp_path):
    """Matrix stores are symlinked between profiles, and a killed gateway must not strand the store."""
    from plugins.platforms.matrix.adapter_crypto import claim_crypto_store, release_crypto_store
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real)
    holder = _spawn_holder(real / "crypto.db")
    try:
        assert asyncio.run(claim_crypto_store(tmp_path / "linked" / "crypto.db", wait=0)) is None
    finally:
        holder.send_signal(signal.SIGKILL)
        holder.wait()
        holder.stdout.close()
    claim = asyncio.run(claim_crypto_store(tmp_path / "linked" / "crypto.db", wait=0))
    assert claim is not None
    release_crypto_store(claim)


def test_unwritable_lock_is_a_refusal_not_a_crash(tmp_path):
    from plugins.platforms.matrix.adapter_crypto import claim_crypto_store
    assert asyncio.run(claim_crypto_store(tmp_path / "missing" / "crypto.db", wait=0)) is None
