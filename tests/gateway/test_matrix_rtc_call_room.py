"""A room while a connected call is live in it: one session, both sides of the call recorded in it as real messages,
texts held until read (and then receipted), one turn at hang-up. No note anywhere: every piece is a message of its
real role, a tool result, or the call-end event itself."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.runtime_history_seed import binding_is_stale, transcript_head
from gateway.config import Platform
from gateway.platforms.base import MessageType
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from persistence_assembly import open_persistence, profile_scope
from plugins.platforms.matrix.rtc.call_room import CALL_ENDED_TEXT, CallRooms, preview
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_matrix_rtc import ME, PEER

ROOM = "!call-room:example.org"


@pytest.fixture
def db(tmp_path):
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, "s", "matrix")
    yield store
    store.close()


def _rows(db):
    return [row.as_wire_row() for row in db.messages.read_transcript("s")]


# ── the minimal API: a real-role message recorded outside any turn ─────────────────────────────────────────────
def test_an_observed_message_is_an_ordinary_row_of_its_role_recorded_once(db):
    first = db.messages.append_observed_message("s", "rtc:c1:u1", "user", "hi Kip", {"origin": "spoken", "call_id": "c1"})
    again = db.messages.append_observed_message("s", "rtc:c1:u1", "user", "hi Kip", {"origin": "spoken", "call_id": "c1"})
    db.messages.append_observed_message("s", "rtc:c1:u2", "assistant", "Hi Alex!", {"origin": "spoken", "call_id": "c1"})
    rows = _rows(db)
    assert first == again and [(r["role"], r["content"]) for r in rows] == [("user", "hi Kip"), ("assistant", "Hi Alex!")]
    assert all(r.get("display_kind") is None and r["display_metadata"]["origin"] == "spoken" for r in rows)
    with pytest.raises(ValueError):
        db.messages.append_observed_message("s", "rtc:c1:u3", "tool", "x", {})


def test_an_observed_message_waits_while_a_turn_holds_the_session(db):
    assert db.coordination.try_acquire_turn_lease(session_id="s", holder="turn-a", ttl_seconds=60)
    with pytest.raises(Exception):
        db.messages.append_observed_message("s", "rtc:c1:u1", "user", "hi", {"origin": "spoken"})
    assert _rows(db) == []


def test_observed_messages_never_make_a_native_binding_stale(db):
    seed_messages(db, "s", {"role": "user", "content": "one"})
    seed_messages(db, "s", {"role": "assistant", "content": "reply one"})
    head = transcript_head(db, "s")
    db.messages.append_observed_message("s", "rtc:c1:u1", "user", "spoken words", {"origin": "spoken"})
    db.messages.append_observed_message("s", "rtc:c1:u2", "assistant", "spoken reply", {"origin": "spoken"})
    seed_messages(db, "s", {"role": "user", "content": "the turn being submitted"})
    assert not binding_is_stale(db, "s", head)
    seed_messages(db, "s", {"role": "assistant", "content": "another runtime answered"})
    seed_messages(db, "s", {"role": "user", "content": "next"})
    assert binding_is_stale(db, "s", head)  # ordinary unseen rows still count


def test_a_native_runtime_gets_exactly_what_was_said_since_its_checkpoint_in_order(db):
    from agent.runtime_history_seed import observed_after
    seed_messages(db, "s", {"role": "user", "content": "earlier turn"})
    seed_messages(db, "s", {"role": "assistant", "content": "earlier answer"})
    head = transcript_head(db, "s")
    assert observed_after(db, "s", None) == []  # no bound session: nothing to catch up
    db.messages.append_observed_message("s", "rtc:c1:u1", "user", "hi Kip", {"origin": "spoken"})
    db.messages.append_observed_message("s", "rtc:c1:u2", "assistant", "Hi! What's up?", {"origin": "spoken"})
    db.messages.append_observed_message("s", "rtc:c1:u3", "user", "remind me about the dentist", {"origin": "spoken"})
    seed_messages(db, "s", {"role": "user", "content": "how much disk is free"})  # the delegated turn's own message
    got = observed_after(db, "s", head)
    assert [(m["role"], m["text"]) for m in got] == [
        ("user", "hi Kip"), ("assistant", "Hi! What's up?"), ("user", "remind me about the dentist")]
    assert observed_after(db, "s", got[-1]["id"]) == []


# ── the exchange: recorded in order, the delegated words become the turn's own message ─────────────────────────
class _Runner:
    """The gateway's own observed-row API (``GatewayAgentCacheMixin.append_observed_message``) over a real storage handle."""

    def __init__(self, db):
        import threading
        from gateway.run_agent_cache import GatewayAgentCacheMixin
        self._session_db, self._agent_cache, self._agent_cache_lock = db, {}, threading.Lock()
        self.session_store = SimpleNamespace(get_or_create_session=lambda source, touch_activity=False: SimpleNamespace(
            session_id="s", session_key="agent:main:matrix:dm:" + source.chat_id))
        self.append_observed_message = GatewayAgentCacheMixin.append_observed_message.__get__(self)
        self._advance_cached_message_count = GatewayAgentCacheMixin._advance_cached_message_count.__get__(self)


class _Adapter:
    def __init__(self, db):
        self.gateway_runner = _Runner(db)

    async def _rtc_room_source(self, room_id):
        return SessionSource(platform=Platform.MATRIX, chat_id=room_id, chat_type="dm", user_id=PEER)


def test_both_sides_are_recorded_in_order_and_a_delegation_takes_the_callers_latest_words(db):
    rooms = CallRooms(_Adapter(db))

    async def run():
        await rooms.record(ROOM, "c1", "user", "hi Kip", "u1")
        await rooms.record(ROOM, "c1", "assistant", "Hi! What's up?", "u2")
        await rooms.record(ROOM, "c1", "user", "how much disk is free", "u3")  # closes the first exchange
        await rooms.record(ROOM, "c1", "assistant", "Let me check.", "u4")
        words = rooms.take_request(ROOM)  # Maple delegates: the room's session takes its turn on these words
        seed_messages(db, "s", {"role": "user", "content": words})  # (the turn's own user row)
        seed_messages(db, "s", {"role": "assistant", "content": "/dev/sda1 has 15.2 GB free of 512 GB."})
        await rooms.record(ROOM, "c1", "assistant", "About fifteen gigs free.", "u5")  # the voiced paraphrase
        await rooms.flush(ROOM, everything=True)
        return words

    words = asyncio.run(run())
    assert words == "how much disk is free"
    assert [(r["role"], r["content"]) for r in _rows(db)] == [
        ("user", "hi Kip"), ("assistant", "Hi! What's up?"),
        ("user", "how much disk is free"), ("assistant", "/dev/sda1 has 15.2 GB free of 512 GB."),
        ("assistant", "Let me check."), ("assistant", "About fifteen gigs free.")]


def test_what_was_said_during_a_running_turn_is_recorded_after_it(db):
    rooms = CallRooms(_Adapter(db))
    assert db.coordination.try_acquire_turn_lease(session_id="s", holder="turn-a", ttl_seconds=60)

    async def run():
        await rooms.record(ROOM, "c1", "user", "and the other disk?", "u1")
        await rooms.record(ROOM, "c1", "assistant", "One moment.", "u2")
        await rooms.record(ROOM, "c1", "user", "thanks", "u3")  # closes the exchange; the lease refuses the write
        assert _rows(db) == [] and rooms.pending_utterances(ROOM) == 3
        db.coordination.release_turn_lease(session_id="s", holder="turn-a")
        await rooms.flush(ROOM, everything=True)

    asyncio.run(run())
    assert [r["content"] for r in _rows(db)] == ["and the other disk?", "One moment.", "thanks"]


# ── held texts: preview, read (with receipt), the rest at hang-up in one turn ──────────────────────────────────
def _text(event_id, text, sender=PEER, name="Alex"):
    source = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="dm", user_id=sender, user_name=name,
                           message_id=event_id)
    return MessageEvent(text=text, source=source, message_id=event_id, user_id=sender, user_name=name)


def test_a_preview_is_the_first_line_only_and_says_when_it_was_cut():
    assert preview(_text("$e", "lunch at 1?\nalso bring the charger")) == {
        "id": "$e", "sender": PEER, "name": "Alex", "text": "lunch at 1?", "truncated": True}


class _Rtc:
    def __init__(self):
        self.previews, self.calls = [], {ROOM: SimpleNamespace(controller=PEER)}

    def holding(self, room_id):
        return room_id == ROOM

    def note_held_message(self, room_id, preview):
        self.previews.append(preview)


def _matrix_adapter():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    receipts, turns = [], []

    async def identity(room_id):
        return SimpleNamespace(display_name="DM", room_topic=None, server_name="example.org", chat_type="dm")

    async def name(room_id, user):
        return "Alex"

    async def receipt(room_id, event_id):
        receipts.append(event_id)
        return True

    async def handle(event):
        turns.append(event)

    adapter._resolve_room_identity, adapter._get_display_name = identity, name
    adapter.send_read_receipt, adapter.handle_message = receipt, handle
    adapter._is_dm_room = lambda room_id: asyncio.sleep(0, result=True)
    adapter._rtc = _Rtc()
    return adapter, receipts, turns


def test_a_text_during_a_call_is_held_without_a_turn_or_receipt_and_previewed():
    adapter, receipts, turns = _matrix_adapter()

    async def run():
        await adapter._handle_text_message(ROOM, PEER, "$e1", 0.0, {"body": "lunch at 1?", "msgtype": "m.text"}, {})
        await adapter._handle_text_message(ROOM, PEER, "$e2", 0.0, {"body": "/stop", "msgtype": "m.text"}, {})
        await asyncio.sleep(0.01)

    asyncio.run(run())
    assert adapter._rtc.previews == [{"id": "$e1", "sender": PEER, "name": "Alex", "kind": "text", "text": "lunch at 1?"}]
    assert [t.text for t in turns] == ["/stop"] and receipts == ["$e2"]  # a command is never held


def test_reading_a_held_text_returns_it_and_sends_its_receipt():
    from plugins.platforms.matrix import tools
    adapter, receipts, turns = _matrix_adapter()

    async def run():
        await adapter._handle_text_message(ROOM, PEER, "$e1", 0.0, {"body": "lunch at 1?", "msgtype": "m.text"}, {})
        await adapter._handle_text_message(ROOM, PEER, "$e2", 0.0, {"body": "also the charger", "msgtype": "m.text"}, {})
        listing = adapter.rtc_held_messages(ROOM)
        read = await adapter.rtc_read_held_messages(ROOM, ["$e1"])
        return listing, read

    listing, read = asyncio.run(run())
    assert [(m["id"], m["read"]) for m in listing] == [("$e1", False), ("$e2", False)]
    assert read == [{"id": "$e1", "sender": PEER, "name": "Alex", "text": "lunch at 1?", "receipt_sent": True}]
    assert receipts == ["$e1"] and [(m["id"], m["read"]) for m in adapter.rtc_held_messages(ROOM)] == [
        ("$e1", True), ("$e2", False)]
    assert turns == []
    assert set(tools.MATRIX_MESSAGES_SCHEMA["parameters"]["properties"]["action"]["enum"]) == {"send", "list", "read"}


def test_hang_up_is_one_turn_the_call_end_and_every_unread_text():
    adapter, receipts, turns = _matrix_adapter()

    async def run():
        for event_id, body in (("$e1", "lunch at 1?"), ("$e2", "also the charger"), ("$e3", "and milk")):
            await adapter._handle_text_message(ROOM, PEER, event_id, 0.0, {"body": body, "msgtype": "m.text"}, {})
        await adapter.rtc_read_held_messages(ROOM, ["$e2"])  # read during the call: Kip already has it
        receipts.clear()
        await adapter._rtc_call_ended(ROOM, "c1", "hung up")
        await asyncio.sleep(0.01)

    asyncio.run(run())
    (wake,) = turns
    assert wake.text == "\n\n".join([CALL_ENDED_TEXT, "lunch at 1?", "and milk"])
    assert wake.message_type == MessageType.TEXT and wake.message_id == "$e3" and wake.source.chat_id == ROOM
    assert wake.source.user_id == PEER and wake.allow_gateway_control is False and not wake.metadata
    assert sorted(receipts) == ["$e1", "$e3"] and adapter.rtc_held_messages(ROOM) == []


def test_hang_up_with_nothing_unread_is_just_the_call_end():
    adapter, _receipts, turns = _matrix_adapter()
    asyncio.run(adapter._rtc_call_ended(ROOM, "c1", "everyone else left"))
    (wake,) = turns
    assert wake.text == CALL_ENDED_TEXT and wake.message_id is None


# ── the service: the hang-up hook only for a connected call ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_the_service_wakes_the_room_only_after_a_connected_call():
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    ended = []

    class Host:
        async def _rtc_call_ended(self, *args):
            ended.append(args)

    svc = MatrixRTCService(Host(), RTCConfig(enabled=True))
    svc._release = lambda call: asyncio.sleep(0)
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active")
    assert not svc.holding(ROOM)  # never connected: not call mode
    call.connected = True
    assert svc.holding(ROOM)
    await svc._end(call, "hung up")
    assert ended == [(ROOM, call.call_id, "hung up", ())]  # no spoken request of the call was still in its turn
    unanswered = Call(room_id="!r2:x", controller=PEER, direction="outgoing", state="calling")
    await svc._end(unanswered, "no answer")
    assert len(ended) == 1


def test_a_text_given_to_the_voice_is_read_receipted_and_recorded_for_kip_and_not_at_hang_up(db):
    """Alex's texts wake the voice with their whole text; once the voice has one it is read (receipt), Kip's session
    gets it as a row of the call (origin text) for his next turn, and only texts never given come back at hang-up."""
    adapter, receipts, turns = _matrix_adapter()
    adapter.__dict__["_rtc_rooms_"] = CallRooms(_Adapter(db))  # the call state, recording into a real session

    async def run():
        for event_id, body in (("$e1", "lunch at 1?\nbring the charger"), ("$e2", "and milk")):
            await adapter._handle_text_message(ROOM, PEER, event_id, 0.0, {"body": body, "msgtype": "m.text"}, {})
        item = adapter._rtc.previews[0]
        await adapter._rtc_text_delivered(ROOM, item["id"], "c1", json.dumps({"type": "matrix_text", "text": item["text"]}))
        await asyncio.sleep(0.01)
        delivered_receipts = list(receipts)
        await adapter._rtc_call_ended(ROOM, "c1", "hung up")
        await asyncio.sleep(0.01)
        return item, delivered_receipts

    item, delivered_receipts = asyncio.run(run())
    assert item["text"] == "lunch at 1?\nbring the charger"  # whole, not the first line
    assert delivered_receipts == ["$e1"]
    rows = [r for r in _rows(db) if "matrix_text" in str(r["content"])]
    assert [(r["role"], json.loads(r["content"])["text"]) for r in rows] == [("user", "lunch at 1?\nbring the charger")]
    meta = rows[0]["display_metadata"]
    assert (json.loads(meta) if isinstance(meta, str) else meta)["origin"] == "text"
    (wake,) = turns
    assert wake.text == "\n\n".join([CALL_ENDED_TEXT, "and milk"])  # only the text the voice never had


def test_like_a_smartwatch_long_texts_and_images_only_notify_and_handing_over_opens_them_for_kip(db):
    """A short plain text reaches the voice whole; a long text or an image only as a notification (kind and a short
    preview) and stays unread. When the voice hands over (ask_kip), Kip's turn gets them in full and they are read.
    Never opened, they come back at hang-up."""
    from plugins.platforms.matrix.rtc.call_room import text_content
    adapter, receipts, turns = _matrix_adapter()
    adapter.__dict__["_rtc_rooms_"] = CallRooms(_Adapter(db))
    paste = "log line\n" * 300
    image = MessageEvent(text="screenshot.png", source=_text("$img", "").source, message_id="$img", user_id=PEER,
                         user_name="Alex", message_type=MessageType.PHOTO, media_urls=["/cache/screenshot.png"],
                         media_types=["image/png"], raw_message={"body": "screenshot.png"})
    later = MessageEvent(text="clip.mp4", source=_text("$vid", "").source, message_id="$vid", user_id=PEER,
                         user_name="Alex", message_type=MessageType.VIDEO, media_urls=["/cache/clip.mp4"],
                         media_types=["video/mp4"])

    async def run():
        long_item = adapter._rtc_rooms.hold(ROOM, _text("$long", paste), 400)
        image_item = adapter._rtc_rooms.hold(ROOM, image, 400)
        await adapter._rtc_deliver_voice_request(ROOM, PEER, "can you open what I sent?", request_id="rtc-x",
                                                 attributed=True)
        await asyncio.sleep(0.01)
        opened_receipts = list(receipts)
        adapter._rtc_rooms.hold(ROOM, later, 400)  # sent after the handover, never opened
        await adapter._rtc_call_ended(ROOM, "c1", "hung up")
        await asyncio.sleep(0.01)
        return long_item, image_item, opened_receipts

    long_item, image_item, opened_receipts = asyncio.run(run())
    assert json.loads(text_content(long_item)) == {"type": "matrix_notification", "from": "Alex", "kind": "long_text",
                                                   "chars": len(paste.strip()), "starts": paste.strip()[:80]}
    assert json.loads(text_content(image_item)) == {"type": "matrix_notification", "from": "Alex", "kind": "image",
                                                    "file": "screenshot.png"}
    voice_turn, wake = turns
    assert voice_turn.message_type == MessageType.VOICE and voice_turn.media_urls == ["/cache/screenshot.png"]
    assert sorted(opened_receipts) == ["$img", "$long"]
    rows = [r for r in _rows(db) if r["content"] == paste]
    assert len(rows) == 1 and rows[0]["role"] == "user"  # the long text, in full, for Kip's turn
    assert wake.media_urls == ["/cache/clip.mp4"] and "clip.mp4" in wake.text  # never opened: back at hang-up


def test_a_group_calls_own_turn_can_hang_up_but_not_place_calls(monkeypatch):
    import threading
    import plugins.platforms.matrix.tools as T
    import gateway.outbound.send as smt
    from plugins.platforms.matrix.rtc.protocol import call_principal
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        asked = []

        class Rtc:
            me = (ME, "DEV")

            async def hangup(self, room_id, *, requested_by):
                asked.append((room_id, requested_by))
                return {"state": "ended", "ended_reason": "hung up"}

        monkeypatch.setattr(smt, "_live_adapter", lambda platform, **kw: (SimpleNamespace(_gateway_loop=loop),
                                                                         SimpleNamespace(_rtc=Rtc())))
        env = {"HERMES_SESSION_PLATFORM": "matrix", "HERMES_SESSION_CHAT_ID": ROOM,
               "HERMES_SESSION_USER_ID": call_principal(ROOM)}
        monkeypatch.setattr(T, "get_session_env", lambda name, default="": env.get(name, default))
        assert json.loads(T.matrix_call({"action": "hangup"}))["state"] == "ended"
        assert asked == [(ROOM, ME)]  # ended as Kip, the call's own decision
        assert "error" in json.loads(T.matrix_call({"action": "start"}))
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_a_delegation_ahead_of_its_own_transcript_carries_those_words_once(db):
    """GPT-Live's ``delegation.created`` carries the caller's own words and can arrive before that utterance's
    ``turn.done`` (live 2026-11-28: "Okay, thanks. That's everything I needed" recorded, then the delegation "Bye.",
    then the "Bye." transcript). The turn gets both, and the late transcript is not taken or recorded again."""
    rooms = CallRooms(_Adapter(db))

    async def run():
        await rooms.record(ROOM, "c1", "user", "Okay, thanks. That's everything I needed", "u1")
        words = rooms.take_request(ROOM, current="Bye.")  # the delegation, ahead of its transcript
        seed_messages(db, "s", {"role": "user", "content": words})
        await rooms.record(ROOM, "c1", "user", " Bye.", "u2")  # the same words, late
        await rooms.record(ROOM, "c1", "assistant", "Bye!", "u3")
        later = rooms.take_request(ROOM)
        await rooms.flush(ROOM, everything=True)
        return words, later

    words, later = asyncio.run(run())
    assert words == "Okay, thanks. That's everything I needed\nBye."
    assert later == ""
    assert [(r["role"], r["content"]) for r in _rows(db)] == [
        ("user", "Okay, thanks. That's everything I needed\nBye."), ("assistant", "Bye!")]


def test_a_delegation_after_its_transcript_takes_the_words_once(db):
    """The usual order (transcript first, then the delegation with the same words) is unchanged."""
    rooms = CallRooms(_Adapter(db))

    async def run():
        await rooms.record(ROOM, "c1", "user", "how much disk is free", "u1")
        words = rooms.take_request(ROOM, current="How much disk is free?")
        await rooms.record(ROOM, "c1", "user", "and the backup?", "u2")  # a new utterance is never swallowed
        return words, rooms.take_request(ROOM)

    assert asyncio.run(run()) == ("how much disk is free", "and the backup?")


def test_a_whole_text_still_unread_is_opened_for_kip_at_the_hand_over(db):
    """A short text the voice had whole but that was not read (its voice cannot be woken by one) reaches Kip's turn
    when the voice hands over, as a row of the call, and is read then."""
    from types import SimpleNamespace
    rooms = CallRooms(_Adapter(db))
    room = rooms._room(ROOM)
    from plugins.platforms.matrix.rtc.call_room import Held
    event = SimpleNamespace(message_id="$t1", text="running late", user_id=PEER, user_name="Alex", media_urls=None)
    room.held.append(Held(event=event, whole=True))

    opened = asyncio.run(rooms.open_for_kip(ROOM, "c1"))
    assert [e.message_id for e in opened] == ["$t1"] and room.held[0].read
    assert [(r["role"], r["content"]) for r in _rows(db)] == [("user", "running late")]
