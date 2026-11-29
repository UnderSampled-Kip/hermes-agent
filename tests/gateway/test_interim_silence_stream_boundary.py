"""A STREAMED exact silence marker through the real GatewayStreamConsumer + a capturing adapter: no marker message may reach
the platform. Drives deltas -> the interim-callback decision (_interim_silence_suppressed, which closes the segment) -> the
accepted final, and reads what the adapter was asked to send/edit."""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.run_turn_runner import _interim_silence_suppressed
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.waiting import async_wait_until


class Capture:
    def __init__(self):
        self.shown = []        # every text handed to send/edit, in order
        adapter = MagicMock()
        adapter.MAX_MESSAGE_LENGTH = 4096
        adapter.SUPPORTS_MESSAGE_EDITING = True
        adapter.SUPPORTS_NATIVE_STREAMING = False
        self.n = 0

        async def send(chat_id=None, content="", **kw):
            self.shown.append(content); self.n += 1
            return SimpleNamespace(success=True, message_id=f"m{self.n}")

        async def edit_message(chat_id=None, message_id=None, content="", **kw):
            self.shown.append(content)
            return SimpleNamespace(success=True)
        adapter.send, adapter.edit_message = send, edit_message
        self.adapter = adapter

    def text(self):
        return "\n".join(self.shown)


async def drive(steps, ctx):
    cap = Capture()
    consumer = GatewayStreamConsumer(cap.adapter, "chat", StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1, cursor=""))
    ticks = []
    drain = consumer._drain_queue

    def counted_drain():
        ticks.append(1)
        return drain()
    consumer._drain_queue = counted_drain  # run() drains once per iteration: the signal that a step was processed
    task = asyncio.create_task(consumer.run())
    for kind, value in steps:
        if kind == "delta":
            consumer.on_delta(value)
        elif kind == "interim":                                   # what the gateway callback does for a streamed message
            if not _interim_silence_suppressed(ctx, value, True, consumer):
                consumer.on_segment_break()
        elif kind == "final":
            consumer.finish(value)
            continue  # the run task ends on its own; awaited below
        # Drains up to now ran before this step; the next one consumes it and the one after starts only once that
        # iteration's sends/edits finished, so the step is fully processed (no clock involved).
        seen = len(ticks)
        await async_wait_until(lambda seen=seen: len(ticks) >= seen + 2, what="the stream consumer to process the step")
    await asyncio.wait_for(task, 5)
    return cap


SILENT_OK = SimpleNamespace(reply_expected=False, persist_user_display_kind=None)
REPLY_EXPECTED = SimpleNamespace(reply_expected=True, persist_user_display_kind=None)


@pytest.mark.asyncio
async def test_streamed_exact_marker_between_real_messages_never_reaches_the_platform():
    cap = await drive([
        ("delta", "Checking first."), ("interim", "Checking first."),
        ("delta", "[SILENT]"), ("interim", "[SILENT]"),
        ("delta", "All done."), ("final", "All done."),
    ], SILENT_OK)
    assert "[SILENT]" not in cap.text()
    assert "Checking first." in cap.text() and "All done." in cap.text()
    assert cap.text().index("Checking first.") < cap.text().index("All done.")           # ordering intact


@pytest.mark.asyncio
async def test_prose_mentioning_a_marker_is_normal_commentary():
    cap = await drive([("delta", "I will reply [SILENT] later."), ("interim", "I will reply [SILENT] later."),
                       ("delta", "Done."), ("final", "Done.")], SILENT_OK)
    assert "I will reply [SILENT] later." in cap.text() and "Done." in cap.text()


@pytest.mark.asyncio
async def test_reply_expected_turn_keeps_the_existing_policy():
    """Not hidden by the interim rule when a reply is expected (the final-reply policy owns that case)."""
    assert _interim_silence_suppressed(REPLY_EXPECTED, "[SILENT]", True, MagicMock()) is False
