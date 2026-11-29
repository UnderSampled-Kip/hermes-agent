"""A Matrix edit crosses the durable native admission boundary, and comes back the same on replay.

2026-11-26 13:52:53: Alex edited his 13:52:01 message; the edit's turn carried ``edits_message_id`` and
``edit_diff_format`` in its metadata, which the envelope's closed Matrix contract (reactions only) refused:
"Native admission refused: invalid_params (metadata)", and he got "Hermes refused this message". The edit tests built
the event but never admitted it.
"""
from dataclasses import replace

import pytest

from gateway.session_envelope import restore_native, snapshot_native
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_matrix_edits import _adapter, _delivered, _edit, _text
from tests.gateway.test_matrix_reaction_admission import matrix_authority  # noqa: F401 (fixture)


async def _real_edits(monkeypatch):
    """The adapter's own edit turns: an edit, then an edit of that edit."""
    producer = _adapter(monkeypatch)
    await producer._on_room_message(_text("D the h ft yhbvryi"))
    await producer._on_room_message(_edit("Do the right thing", "$edit1"))
    await producer._on_room_message(_edit("Do the right thing now", "$edit2"))
    return _delivered(producer)[1:]


def _as_allowed_sender(event):
    """The producer's fixture sender, as the authority's allowlisted Matrix user."""
    from tests.gateway.test_matrix_reaction_admission import USER
    return replace(event, user_id=USER, source=replace(event.source, user_id=USER))


@pytest.mark.asyncio
async def test_an_edit_and_an_edit_of_an_edit_are_admitted_and_replay_their_metadata(matrix_authority, monkeypatch):
    authority, _adapter_of_authority = matrix_authority
    for edit in map(_as_allowed_sender, await _real_edits(monkeypatch)):
        receipt = await authority.admit_native(edit)
        assert receipt.status != "terminal"
        rows = authority.persistence.admissions.list(session_id=receipt.ref.session_id, pending_only=False)
        payload = next(r.payload for r in rows if r.payload["native_text_v1"]["event"]["message_id"]
                       == edit.message_id)
        assert payload["native_text_v1"]["event"]["metadata"] == edit.metadata
        restored = restore_native(payload, authority.runner)
        assert restored.metadata == edit.metadata and restored.text == edit.text
    assert edit.metadata["previous_edit_id"] == "$edit1"


@pytest.mark.asyncio
async def test_edit_metadata_is_closed_and_bounded(matrix_authority, monkeypatch):
    authority, _ = matrix_authority
    edit = _as_allowed_sender((await _real_edits(monkeypatch))[0])
    for metadata in (
        {"edit_diff_format": "word"},  # names no edited message
        {"edits_message_id": "$orig", "spoofed": True},
        {"edits_message_id": "$orig", "gateway_session_id": "forged"},
        {"edits_message_id": 7},
        {"edits_message_id": "$" + "x" * 600},
        {"edits_message_id": "$orig", "previous_edit_id": ""},
        {"edits_message_id": "$orig", "edit_diff_format": "x" * 300},
        {"edits_message_id": "$orig", "matrix_reaction": {}},
    ):
        with pytest.raises(AuthorityRefusal, match="invalid_params") as raised:
            snapshot_native(authority.runner, replace(edit, metadata=metadata))
        assert raised.value.field == "metadata"
