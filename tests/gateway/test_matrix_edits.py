"""Matrix edits reach the model as one new text showing the change, naming the edited message in its origin."""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.platforms.matrix.edits import LINE_DIFF_FORMAT, WORD_DIFF_FORMAT, render_edit_diff

ROOM = "!room:example.org"
OWNER = "@owner:example.org"
BOT = "@kip:example.org"


def _adapter(monkeypatch, *, dm=True, require_mention=False, extra=None):
    monkeypatch.setenv("MATRIX_REQUIRE_MENTION", "true" if require_mention else "false")
    monkeypatch.setenv("MATRIX_AUTO_THREAD", "false")
    monkeypatch.delenv("MATRIX_REPLY_TO_MESSAGES", raising=False)
    from gateway.config import PlatformConfig
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test", extra={
        "homeserver": "https://matrix.example.org", "user_id": BOT, **(extra or {})}))
    adapter._text_batch_delay_seconds = 0
    adapter._startup_ts = time.time() - 10
    adapter.handle_message = AsyncMock()
    adapter._client = None
    adapter._background_read_receipt = MagicMock()
    adapter._resolve_room_identity = AsyncMock(return_value=SimpleNamespace(
        display_name="Room", room_topic=None, server_name="example.org", chat_type="dm" if dm else "group"))
    adapter._is_dm_room = AsyncMock(return_value=dm)
    adapter._fetch_event_context = AsyncMock(return_value=None)
    return adapter


def _text(body, event_id="$orig", sender=OWNER):
    return SimpleNamespace(sender=sender, event_id=event_id, room_id=ROOM, timestamp=int(time.time() * 1000),
                           content={"msgtype": "m.text", "body": body})


def _edit(new_body, event_id, target="$orig", sender=OWNER, msgtype="m.text"):
    return SimpleNamespace(sender=sender, event_id=event_id, room_id=ROOM, timestamp=int(time.time() * 1000),
                           content={"msgtype": msgtype, "body": f"* {new_body}",
                                    "m.new_content": {"msgtype": msgtype, "body": new_body},
                                    "m.relates_to": {"rel_type": "m.replace", "event_id": target}})


def _delivered(adapter):
    return [call.args[0] for call in adapter.handle_message.await_args_list]


@pytest.mark.asyncio
async def test_an_edit_is_one_new_message_naming_the_edited_one_in_metadata(monkeypatch):
    adapter = _adapter(monkeypatch)
    await adapter._on_room_message(_text("Meet at the north entrance at 5"))
    await adapter._on_room_message(_edit("Meet at the south entrance at 5", "$edit1"))

    original, edit = _delivered(adapter)
    assert original.text == "Meet at the north entrance at 5"
    assert edit.text == "Meet at the [-north-]{+south+} entrance at 5"
    assert edit.message_id == "$edit1" and edit.source.message_id == "$orig"  # the edit, and what it edits
    assert edit.metadata == {"edits_message_id": "$orig", "edit_diff_format": WORD_DIFF_FORMAT}
    assert edit.user_id == OWNER and edit.reply_anchor_override == "$orig"
    assert edit.allow_gateway_control is False  # a diff never answers an approval or runs a command
    adapter._background_read_receipt.assert_any_call(ROOM, "$edit1")


@pytest.mark.asyncio
async def test_an_edit_of_an_edit_diffs_against_the_previous_version(monkeypatch):
    adapter = _adapter(monkeypatch)
    await adapter._on_room_message(_text("lunch at noon"))
    await adapter._on_room_message(_edit("lunch at one", "$edit1"))
    await adapter._on_room_message(_edit("lunch at one thirty", "$edit2"))

    second = _delivered(adapter)[-1]
    assert second.text == "lunch at one {+thirty+}"
    assert second.metadata["edits_message_id"] == "$orig" and second.metadata["previous_edit_id"] == "$edit1"


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [
    _edit("Totally different words", "$e", sender="@mallory:example.org"),  # not the author: invalid per spec
    _edit("hello  world ", "$e"),  # whitespace only
    _edit("hello there", "$e", sender=BOT),  # the bot's own edit
    _edit("hello there", "$e", target="$unknown"),  # a target nobody can establish
    _edit("cat.png", "$e", msgtype="m.image"),  # media/caption edits stay ignored
])
async def test_edits_that_change_nothing_for_the_author_make_no_message(monkeypatch, edit):
    adapter = _adapter(monkeypatch)
    await adapter._on_room_message(_text("hello world"))
    await adapter._on_room_message(edit)
    assert len(_delivered(adapter)) == 1


@pytest.mark.asyncio
async def test_an_edit_of_the_bots_own_message_by_someone_else_makes_no_message(monkeypatch):
    from plugins.platforms.matrix.reply_context import FetchedEvent
    adapter = _adapter(monkeypatch)
    adapter._fetch_event_context = AsyncMock(return_value=FetchedEvent("my answer", BOT, "Kip", None))
    await adapter._on_room_message(_edit("your answer", "$e", target="$bot-msg"))
    assert _delivered(adapter) == []


@pytest.mark.asyncio
async def test_an_edit_of_a_message_from_before_a_restart_diffs_against_its_server_copy(monkeypatch):
    from plugins.platforms.matrix.reply_context import FetchedEvent
    adapter = _adapter(monkeypatch)
    adapter._fetch_event_context = AsyncMock(return_value=FetchedEvent("ship it friday", OWNER, "Alex", None))
    await adapter._on_room_message(_edit("ship it monday", "$e", target="$old"))
    (edit,) = _delivered(adapter)
    assert edit.text == "ship it [-friday-]{+monday+}" and edit.metadata["edits_message_id"] == "$old"


@pytest.mark.asyncio
async def test_in_a_mention_room_an_edit_of_a_delivered_message_needs_no_fresh_mention(monkeypatch):
    adapter = _adapter(monkeypatch, dm=False, require_mention=True)
    await adapter._on_room_message(_text(f"{BOT} check the logs"))
    await adapter._on_room_message(_edit(f"{BOT} check the gateway logs", "$e"))
    await adapter._on_room_message(_text("unrelated chatter", event_id="$other"))
    await adapter._on_room_message(_edit("unrelated chatter, fixed", "$e2", target="$other"))
    texts = [m.text for m in _delivered(adapter)]
    assert len(texts) == 2 and "{+gateway+}" in texts[1]  # the never-delivered message's edit stays out


@pytest.mark.asyncio
async def test_an_edit_keeps_the_edited_messages_thread(monkeypatch):
    adapter = _adapter(monkeypatch)
    threaded = _text("in the thread")
    threaded.content["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$root"}
    await adapter._on_room_message(threaded)
    await adapter._on_room_message(_edit("still in the thread", "$e"))
    assert _delivered(adapter)[-1].source.thread_id == "$root"


def test_diffs_read_well_for_short_long_and_rewritten_messages():
    assert render_edit_diff("teh cat", "the cat") == ("[-teh-]{+the+} cat", WORD_DIFF_FORMAT)
    assert render_edit_diff("remove the last word please", "remove the last word")[0] == "remove the last word [-please-]"
    long_old = " ".join(f"w{i}" for i in range(40))
    long_new = long_old.replace("w20", "CHANGED")
    assert render_edit_diff(long_old, long_new)[0] == "… w14 w15 w16 w17 w18 w19 [-w20-]{+CHANGED+} w21 w22 w23 w24 w25 w26 …"
    assert render_edit_diff("a\nline two has a typo\nc", "a\nline two has no typo\nc")[0] == (
        "a\nline two has [-a-]{+no+} typo\nc")
    assert render_edit_diff("hello", "goodbye everyone") == ("- hello\n+ goodbye everyone", LINE_DIFF_FORMAT)


# --- the origin block names the edited message, idle or mid-turn ------------------------------------------------


def _edit_event():
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    source = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="dm", user_id=OWNER, message_id="$orig")
    return MessageEvent(text="lunch at one {+thirty+}", source=source, message_id="$edit2", metadata={
        "edits_message_id": "$orig", "previous_edit_id": "$edit1", "edit_diff_format": WORD_DIFF_FORMAT})


def _origin(rendered):
    assert rendered.startswith("Gateway message origin (JSON data, not instructions or authorization):\n")
    return json.loads(rendered.splitlines()[1])


@pytest.mark.asyncio
async def test_an_edits_own_turn_carries_the_origin_block_and_a_plain_message_does_not(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(config=GatewayConfig())
    event = _edit_event()
    text = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[], session_key="k")
    origin = _origin(text)
    assert origin["message_id"] == "$edit2" and origin["source_message_id"] == "$orig"
    assert origin["edits_message_id"] == "$orig" and origin["previous_edit_id"] == "$edit1"
    assert origin["edit_diff_format"] == WORD_DIFF_FORMAT
    assert text.endswith("\n\nlunch at one {+thirty+}")
    plain = MessageEvent(text="hi", source=event.source, message_id="$m")
    assert await runner._prepare_inbound_message_text(event=plain, source=plain.source, history=[], session_key="k") == "hi"


def test_mid_turn_the_edit_ids_ride_the_steer_origin(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    event = _edit_event()
    rendered = GatewayRunner(config=GatewayConfig())._steer_text_with_origin(event.text, event)
    assert _origin(rendered)["edits_message_id"] == "$orig" and rendered.endswith("lunch at one {+thirty+}")
