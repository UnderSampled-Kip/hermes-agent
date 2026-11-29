"""Matrix-produced reaction events cross the durable native admission boundary safely."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_envelope import restore_native, snapshot_native
from persistence.core.errors import AuthorityRefusal
from plugins.platforms.matrix.adapter import MatrixAdapter
from plugins.platforms.matrix.reactions import ReactionTarget

ROOM, BOT, USER = "!room:hs", "@bot:hs", "@owner:hs"
TARGET, REACTION, REDACTION = "$target", "$reaction", "$redaction"


async def _matrix_event(adapter, action="added"):
    adapter._resolve_room_identity = _async_value(SimpleNamespace(display_name="Room", room_topic=None,
                                                                    server_name=None))
    adapter._is_dm_room = _async_value(False)
    adapter._get_display_name = _async_value("Alex")
    target = ReactionTarget("$thread", "Target message", BOT, "Kip")
    event_id = REACTION if action == "added" else REDACTION
    if action == "removed":
        return await adapter._reaction_message_event(
            event_id, ROOM, USER, TARGET, "👍", action, target, reaction_event_id=REACTION)
    return await adapter._reaction_message_event(event_id, ROOM, USER, TARGET, "👍", action, target)


def _async_value(value):
    async def get(*_args, **_kwargs):
        return value
    return get


@pytest_asyncio.fixture
async def matrix_authority(tmp_path, monkeypatch):
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", USER)
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = MatrixAdapter(PlatformConfig(enabled=True, extra={"homeserver": "https://hs.invalid",
                                                                 "user_id": BOT}))
    adapter._user_id = BOT
    adapter.gateway_runner, runner.adapters = runner, {Platform.MATRIX: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="matrix-reactions")
    yield authority, adapter
    authority.persistence.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "message_id", "reaction_id"), [
    ("added", REACTION, REACTION),
    ("removed", REDACTION, REACTION),
])
async def test_matrix_reaction_add_and_removal_are_durably_admitted_with_context(
        matrix_authority, action, message_id, reaction_id):
    authority, adapter = matrix_authority
    event = await _matrix_event(adapter, action)

    receipt = await authority.admit_native(event)

    assert receipt.status != "terminal"
    rows = authority.persistence.admissions.list(session_id=receipt.ref.session_id, pending_only=False)
    assert len(rows) == 1
    payload = rows[0].payload
    saved = payload["native_text_v1"]
    assert payload["text"] == f"reaction:{action}:👍"
    assert saved["event"]["message_id"] == message_id
    assert saved["event"]["reply_to_message_id"] == TARGET
    assert saved["event"]["reply_to_text"] == "Target message"
    assert saved["event"]["metadata"] == {
        "matrix_reaction": {"action": action, "emoji": "👍", "target_event_id": TARGET,
                            "reaction_event_id": reaction_id}
    }
    restored = restore_native(payload, authority.runner)
    assert restored.metadata == saved["event"]["metadata"]
    assert (restored.message_id, restored.reply_to_message_id, restored.reply_to_text) == (
        message_id, TARGET, "Target message")


@pytest.mark.asyncio
async def test_matrix_reaction_metadata_is_closed_platform_gated_and_bounded(matrix_authority):
    authority, adapter = matrix_authority
    event = await _matrix_event(adapter)
    variants = [
        {"matrix_reaction": {"action": "unknown", "emoji": "👍", "target_event_id": TARGET,
                              "reaction_event_id": REACTION}},
        {"matrix_reaction": {"action": "added", "emoji": "👍", "target_event_id": TARGET,
                              "reaction_event_id": REACTION, "authorization": True}},
        {"matrix_reaction": {"action": "added", "emoji": "👍", "target_event_id": TARGET,
                              "reaction_event_id": REACTION}, "gateway_session_id": "forged"},
        {"matrix_reaction": {"action": "added", "emoji": "👍" * 33, "target_event_id": TARGET,
                              "reaction_event_id": REACTION}},
        {"matrix_reaction": {"action": "added", "emoji": "👍", "target_event_id": TARGET,
                              "reaction_event_id": 7}},
        {"matrix_reaction": {"action": "added", "emoji": "👍", "target_event_id": TARGET,
                              "reaction_event_id": REACTION}, "spoofed": {"internal": True}},
    ]
    for metadata in variants:
        with pytest.raises(AuthorityRefusal, match="invalid_params") as raised:
            snapshot_native(authority.runner, replace(event, metadata=metadata))
        assert raised.value.field == "metadata"

    foreign = replace(event, source=replace(event.source, platform=Platform.WHATSAPP))
    with pytest.raises(AuthorityRefusal, match="invalid_params") as raised:
        snapshot_native(authority.runner, foreign)
    assert raised.value.field == "metadata"


@pytest.mark.asyncio
async def test_ordinary_matrix_text_and_existing_whatsapp_projection_remain_unchanged(matrix_authority):
    authority, adapter = matrix_authority
    ordinary = await _matrix_event(adapter)
    ordinary = replace(ordinary, text="ordinary text", message_id="$text", metadata={})
    assert snapshot_native(authority.runner, ordinary)["text"] == "ordinary text"

    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    wa = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(authority.runner.config.sessions_dir)}))
    authority.runner.adapters[Platform.WHATSAPP] = wa
    wa_event = replace(ordinary, source=wa.build_source(chat_id="15551234567@s.whatsapp.net",
                                                        user_id="15551234567@s.whatsapp.net"),
                       metadata={"whatsapp_native_type": "reactionMessage",
                                 "whatsapp_native": {"reaction": {"text": "👍", "messageId": "x"}}})
    saved = snapshot_native(authority.runner, wa_event)["native_text_v1"]["event"]["metadata"]
    assert saved == wa_event.metadata
