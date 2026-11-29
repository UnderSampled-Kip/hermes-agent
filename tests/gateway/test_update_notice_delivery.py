"""An update's result notice is delivered once, or kept for the next gateway: never claimed on a failed send.

The adapter contract: ``send`` returns a ``SendResult`` and reports a failure as ``success=False`` instead of raising
(Matrix does, for every error). On 2026-11-28 the old gateway's watcher sent the "update finished" notice while its
Matrix client was being torn down for the update's restart; the send returned ``success=False`` ("'NoneType' object
has no attribute 'send_message_event'"), yet the watcher logged "notified" and deleted the markers, so the next gateway
had nothing to deliver and the requester never heard the result.
"""
import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.platforms.base import SendResult
from tests.gateway.test_update_streaming import _make_runner

TORN_DOWN = SendResult(success=False, error="'NoneType' object has no attribute 'send_message_event'")
PENDING = {"platform": "telegram", "chat_id": "111", "user_id": "222", "session_key": "agent:main:telegram:dm:111"}


def _markers(home):
    home.mkdir(exist_ok=True)
    (home / ".update_pending.json").write_text(json.dumps(PENDING))
    (home / ".update_output.txt").write_text("✓ Code updated!\n", encoding="utf-8")
    (home / ".update_exit_code").write_text("0")


def _adapter(result):
    adapter, sent = AsyncMock(), []

    async def send(chat_id, text, **kwargs):
        sent.append(text)
        return result
    adapter.send.side_effect = send
    return adapter, sent


@pytest.mark.asyncio
async def test_a_final_notice_the_retiring_adapter_cannot_send_is_kept_for_the_next_gateway(tmp_path, caplog):
    home = tmp_path / "hermes"
    _markers(home)
    old, attempted = _adapter(TORN_DOWN)
    runner = _make_runner()
    runner.adapters = {Platform.TELEGRAM: old}
    with patch("gateway.run._hermes_home", home), caplog.at_level("INFO", logger="gateway.run"):
        await asyncio.wait_for(runner._watch_update_progress(poll_interval=0.01, stream_interval=0.01, timeout=5), 5)
    assert any("update finished" in text.lower() for text in attempted)  # it was tried, once
    assert "notified" not in caplog.text
    assert all((home / name).exists() for name in (".update_pending.json", ".update_exit_code", ".update_output.txt"))

    new, delivered = _adapter(SendResult(success=True, message_id="$event"))
    next_gateway = _make_runner()
    next_gateway.adapters = {Platform.TELEGRAM: new}
    with patch("gateway.run._hermes_home", home):
        assert await next_gateway._send_update_notification() is True
    assert len(delivered) == 1 and "Code updated!" in delivered[0]
    assert not any(home.glob(".update_*"))


@pytest.mark.asyncio
async def test_a_recovery_send_that_fails_keeps_the_markers_without_resending(tmp_path):
    home = tmp_path / "hermes"
    _markers(home)
    adapter, attempted = _adapter(TORN_DOWN)
    runner = _make_runner()
    runner.adapters = {Platform.TELEGRAM: adapter}
    with patch("gateway.run._hermes_home", home):
        assert await runner._send_update_notification() is True  # settled for this process: no resend loop
    assert len(attempted) == 1
    assert (home / ".update_pending.json").exists() and not (home / ".update_pending.claimed.json").exists()
    assert (home / ".update_exit_code").exists() and (home / ".update_output.txt").exists()
