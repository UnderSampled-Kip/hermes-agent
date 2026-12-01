"""The hang-up wake answers to what it carries: the call end alone expects no reply, a held text keeps its own.

``_rtc_call_ended`` bundles the call end with the texts held unread during the call. A held text was built by the
same ``_build_inbound_event`` as a typed turn, so it carries that turn's ``reply_expected`` (False under
``allow_silent_replies`` for a non-command text, else unknown). The bundle used to drop it, and a healthy ``[SILENT]``
final on a hang-up with UnderSampled's notes became the "needed a reply" warning. Driven through the real Matrix adapter
(held texts, hang-up) and the real gateway turn path with a mocked agent result.
"""

import pytest

from gateway.run_turn import _unexpected_silence_reply
from tests.gateway.test_gateway_silence_tokens import _runner
from tests.gateway.test_matrix_rtc_call_room import ROOM, _matrix_adapter, _text
from tests.gateway.test_platform_allow_silence import _live, _result


async def _hang_up(texts=(), *, allow_silent=True, held=()):
    """The hang-up wake the real adapter dispatches after ``texts`` arrived (and ``held`` events were held) mid-call."""
    adapter, _receipts, turns = _matrix_adapter()
    adapter.config.extra["allow_silent_replies"] = allow_silent
    for n, body in enumerate(texts):
        await adapter._handle_text_message(ROOM, "@peer:example.org", f"$t{n}", 0.0,
                                           {"body": body, "msgtype": "m.text"}, {})
    for event in held:
        adapter._rtc_rooms.hold(ROOM, event)
    await adapter._rtc_call_ended(ROOM, "c1", "hung up")
    (wake,) = turns
    return wake


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_silent", [True, False])
async def test_the_call_end_alone_may_stay_silent(monkeypatch, tmp_path, allow_silent):
    wake = await _hang_up(allow_silent=allow_silent)
    assert wake.reply_expected is False

    assert await _live(_runner(monkeypatch, tmp_path), wake, _result(final_response="[SILENT]")) == ""


@pytest.mark.asyncio
async def test_held_notes_under_allow_silent_replies_may_stay_silent(monkeypatch, tmp_path):
    """The observed case: UnderSampled's notes held during the call, then hang-up, then a healthy [SILENT]."""
    wake = await _hang_up(["lunch at 1?", "also the charger"])
    assert wake.text.endswith("lunch at 1?\n\nalso the charger") and wake.reply_expected is False

    assert await _live(_runner(monkeypatch, tmp_path), wake, _result(final_response="[SILENT]")) == ""


@pytest.mark.asyncio
async def test_held_notes_keep_the_reply_rule_without_allow_silent_replies(monkeypatch, tmp_path):
    wake = await _hang_up(["lunch at 1?"], allow_silent=False)
    assert wake.reply_expected is None

    response = await _live(_runner(monkeypatch, tmp_path), wake, _result(final_response="[SILENT]"))

    assert response == _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_a_held_message_that_expected_a_reply_keeps_expecting_one(monkeypatch, tmp_path):
    addressed = _text("$asked", "can you check the build?")
    addressed.reply_expected = True
    wake = await _hang_up(["fyi"], held=[addressed])
    assert wake.reply_expected is True

    response = await _live(_runner(monkeypatch, tmp_path), wake, _result(final_response="[SILENT]"))

    assert response == _unexpected_silence_reply()


@pytest.mark.asyncio
async def test_an_ordinary_reply_is_delivered(monkeypatch, tmp_path):
    wake = await _hang_up(["lunch at 1?"])

    response = await _live(_runner(monkeypatch, tmp_path), wake, _result(final_response="1 works, see you then."))

    assert response == "1 works, see you then."


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"failed": True, "error": "provider error"},
    {"failed": True, "error": "provider error", "final_response": ""},
    {"final_response": ""},
    {"partial": True, "completed": False, "final_response": "", "error": "Response truncated"},
    {"interrupted": True, "api_calls": 0, "final_response": ""},
], ids=["failed-marker", "failed-blank", "blank", "partial-blank", "never-ran"])
async def test_failures_and_empty_results_present_as_on_a_reply_expected_turn(monkeypatch, tmp_path, changes):
    """A failed, blank or never-run turn presents as it would without the opt-in: its notice is not silence."""
    silent_ok = await _hang_up(["lunch at 1?"])
    strict = await _hang_up(["lunch at 1?"], allow_silent=False)

    shown = await _live(_runner(monkeypatch, tmp_path), strict, _result(**changes))
    hidden = await _live(_runner(monkeypatch, tmp_path), silent_ok, _result(**changes))

    assert shown and hidden == shown
