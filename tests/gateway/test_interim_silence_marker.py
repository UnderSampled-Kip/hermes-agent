"""An exact whole-message silence marker is not commentary where silence is allowed, for every runtime (shared gateway
interim callback helper). Prose that mentions a marker, normal commentary and reply-expected turns are unchanged."""
from types import SimpleNamespace

import pytest

from gateway.run_turn_runner import _interim_silence_suppressed


class Consumer:
    def __init__(self): self.breaks = 0
    def on_silent_segment_break(self): self.breaks += 1


@pytest.mark.parametrize("text,reply_expected,kind,suppressed", [
    ("[SILENT]", False, None, True), ("NO_REPLY", False, None, True), ("[SILENT] ", False, None, True),
    ("[SILENT]", None, "internal_notification", True),                     # machinery turn may go silent
    ("[SILENT]", True, None, False),                            # a reply is expected: not hidden here
    ("I will say [SILENT] when done", False, None, False),      # mention inside prose
    ("checking the config first", False, None, False),          # ordinary commentary
    ("", False, None, False),
])
def test_interim_silence_rule(text, reply_expected, kind, suppressed):
    ctx = SimpleNamespace(reply_expected=reply_expected, persist_user_display_kind=kind)
    assert _interim_silence_suppressed(ctx, text, False, Consumer()) is suppressed


def test_a_suppressed_streamed_marker_still_closes_its_segment_but_a_normal_one_is_left_to_the_caller():
    c = Consumer()
    ctx = SimpleNamespace(reply_expected=False, persist_user_display_kind=None)
    assert _interim_silence_suppressed(ctx, "[SILENT]", True, c) is True and c.breaks == 1
    assert _interim_silence_suppressed(ctx, "real commentary", True, c) is False and c.breaks == 1
