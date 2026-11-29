"""Matrix reply relations: the gateway's reply anchors are opt-in (``reply_to_messages``, default off); explicit
replies always relate."""

from unittest.mock import AsyncMock, MagicMock

import pytest

ROOM = "!room:example.org"


def _adapter(monkeypatch, *, extra=None):
    monkeypatch.delenv("MATRIX_REPLY_TO_MESSAGES", raising=False)
    from gateway.config import PlatformConfig
    from plugins.platforms.matrix.adapter import MatrixAdapter
    return MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@kip:example.org", **(extra or {})}))


async def _sent_relation(adapter, **kwargs):
    adapter._client = MagicMock(send_message_event=AsyncMock(return_value="$sent"))
    adapter._encryption = False
    await adapter.send(ROOM, "answer", **kwargs)
    return adapter._client.send_message_event.await_args.args[2].get("m.relates_to")


@pytest.mark.asyncio
async def test_a_gateway_reply_anchor_posts_plain_by_default(monkeypatch):
    adapter = _adapter(monkeypatch)
    assert await _sent_relation(adapter, reply_to="$question") is None
    # In a thread the relation stays a thread one, falling back to its root rather than the anchor.
    assert (await _sent_relation(adapter, reply_to="$question", metadata={"thread_id": "$root"}))[
        "m.in_reply_to"] == {"event_id": "$root"}


@pytest.mark.asyncio
async def test_reply_to_messages_turns_reply_anchors_back_on(monkeypatch):
    adapter = _adapter(monkeypatch, extra={"reply_to_messages": True})
    assert await _sent_relation(adapter, reply_to="$question") == {"m.in_reply_to": {"event_id": "$question"}}


@pytest.mark.asyncio
async def test_an_explicit_reply_relates_whatever_the_setting(monkeypatch):
    adapter = _adapter(monkeypatch)
    relation = await _sent_relation(adapter, reply_to="$earlier", metadata={"matrix_explicit_reply": True})
    assert relation == {"m.in_reply_to": {"event_id": "$earlier"}}
