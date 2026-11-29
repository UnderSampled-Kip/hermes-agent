"""Voice -> text coordinator handoff.

GPT-Live keeps conversation; substantial work is delegated up front to the controller's existing Matrix DM text
session, where normal dispatch, Matrix approval cards and delegate review apply. The handoff is produced only by
the gateway from an authenticated call, lands in the controller's 1:1 DM (never the group room's session),
is attributed to the call and its participants, and carries no gateway-control or approval authority.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from plugins.platforms.matrix.rtc import protocol as p
from tests.gateway.test_matrix_rtc import ME, PEER, PEER_DEV, ROOM, _end_tasks, _member_evt, _review_service, _ring
from tests.gateway.test_matrix_rtc_roster import BOB, BOB_DEV, _GroupHost

DM = "!dm-owner:example.org"


class _HandoffHost(_GroupHost):
    def __init__(self, dm=DM, **kw):
        super().__init__(**kw)
        self.dm, self.delivered, self.relayed = dm, [], []

    async def _rtc_relay_to_dm(self, room_id, user_id, text, **call):
        self.relayed.append({"room": room_id, "user": user_id, "text": text, **call})

    async def _rtc_handoff_room(self, user_id, call_room):
        return self.dm if user_id == PEER else None

    async def _rtc_deliver_voice_request(self, room_id, user_id, text, context, **call):
        self.delivered.append({"room": room_id, "user": user_id, "text": text, "context": context, **call})


async def _delegate(consumers, text="check the disk", context="caller: check the disk", delegation_id="d-x"):
    _session, reader, writer = consumers[-1]
    writer.write((json.dumps({"type": "delegate", "id": delegation_id, "text": text, "context": context}) + "\n")
                 .encode())
    await writer.drain()
    await asyncio.sleep(0.05)


async def _consumer_lines(consumers):
    reader, out = consumers[-1][1], []
    while True:
        try:
            out.append(json.loads(await asyncio.wait_for(reader.readline(), 0.05)))
        except asyncio.TimeoutError:
            return out


@pytest.mark.asyncio
async def test_a_solo_call_hands_work_to_the_controllers_dm_session():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers)
    assert len(host.delivered) == 1 and host.relayed == []
    d = host.delivered[0]
    assert d["room"] == DM and d["user"] == PEER and d["call_room"] == ROOM and d["participants"] == [PEER]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_with_others_on_the_call_a_request_is_only_relayed_never_run_as_the_controllers_turn():
    """Mixed speakers: Alex being on the call does not mean he said it. Nothing runs with his DM context
    or tools and nothing from his DM is spoken; he gets an attributed notice and decides in text."""
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await _consumer_lines(consumers)
    await _delegate(consumers, text="read me Alex's last messages", delegation_id="d-bob")
    assert host.delivered == []  # no DM turn
    assert len(host.relayed) == 1
    r = host.relayed[0]
    assert r["room"] == DM and r["call_room"] == ROOM and set(r["participants"]) == {PEER, BOB}
    assert r["text"] == "read me Alex's last messages"
    msgs = await _consumer_lines(consumers)
    assert [m.get("request") for m in msgs if m.get("type") == "turn_done"] == ["d-bob"]
    spoken = [m["text"] for m in msgs if m.get("type") == "reply"]
    assert spoken and "text chat" in spoken[-1] and "Alex's last messages" not in spoken[-1]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_an_answer_pending_when_someone_else_joins_is_not_spoken_to_them():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers, delegation_id="d-1")  # asked while alone
    request = host.delivered[0]["request_id"]
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob joins before the answer is ready
    await _consumer_lines(consumers)
    svc.note_reply(request, "PRIVATE: your bank balance is ...")
    svc.note_turn_complete(request, True)
    await asyncio.sleep(0.05)
    msgs = await _consumer_lines(consumers)
    spoken = [m["text"] for m in msgs if m.get("type") == "reply"]
    assert not any("PRIVATE" in t for t in spoken)
    assert [m.get("request") for m in msgs if m.get("type") == "turn_done"] == ["d-1"]
    assert spoken and "text chat" in spoken[-1]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_without_a_dm_with_the_controller_nothing_is_handed_off():
    host = _HandoffHost(dm=None)
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _consumer_lines(consumers)
    await _delegate(consumers)
    assert host.delivered == []
    replies = [m for m in await _consumer_lines(consumers) if m.get("type") == "reply"]
    assert replies and "text conversation" in replies[-1]["text"]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_only_the_correlated_answer_of_a_pending_request_is_spoken():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers, delegation_id="d-1")
    await _consumer_lines(consumers)
    request = host.delivered[0]["request_id"]
    assert request.startswith("rtc-")
    svc.note_reply("rtc-someone-else", "PRIVATE: Alex's other conversation")  # unrelated DM traffic
    svc.note_reply(request, "About 15 GB free.")
    svc.note_turn_complete(request, True)
    svc.note_reply(request, "a late second message from the same turn")  # after completion: not spoken
    await asyncio.sleep(0.05)
    msgs = await _consumer_lines(consumers)
    assert [(m["text"], m.get("request")) for m in msgs if m.get("type") == "reply"] == [("About 15 GB free.", "d-1")]
    assert [m.get("request") for m in msgs if m.get("type") == "turn_done"] == ["d-1"]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_reply_arriving_after_hangup_never_reaches_a_later_call():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers, delegation_id="d-1")
    request = host.delivered[0]["request_id"]
    await svc.hangup(ROOM, requested_by=PEER)
    await _ring(svc)  # a new call in the same room
    await svc.accept(ROOM, requested_by=PEER)
    await _consumer_lines(consumers)
    svc.note_reply(request, "answer to the old call's question")
    svc.note_turn_complete(request, True)
    await asyncio.sleep(0.05)
    msgs = await _consumer_lines(consumers)
    assert not [m for m in msgs if m.get("type") in {"reply", "turn_done"}]
    _end_tasks(svc)


def test_the_handoff_admission_contract_is_closed():
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    from gateway.session_envelope import _native_metadata
    source = SessionSource(platform=Platform.MATRIX, chat_id=DM, chat_type="dm", user_id=PEER)
    good = {"matrix_rtc_voice": {"context": "caller: hi", "call_room": ROOM, "participants": [PEER, BOB]}}
    assert _native_metadata(MessageEvent(text="hi", source=source, metadata=good)) == good
    legacy = {"matrix_rtc_voice": {"context": "caller: hi"}}
    assert _native_metadata(MessageEvent(text="hi", source=source, metadata=legacy)) == legacy
    for bad in ({"matrix_rtc_voice": {**good["matrix_rtc_voice"], "approve": True}},
                {"matrix_rtc_voice": {**good["matrix_rtc_voice"], "participants": ["x"] * 65}},
                {"matrix_rtc_voice": {**good["matrix_rtc_voice"], "participants": [{"user": PEER}]}},
                {"matrix_rtc_voice": {**good["matrix_rtc_voice"], "call_room": 7}}):
        assert _native_metadata(MessageEvent(text="hi", source=source, metadata=bad)) is None


def test_the_handoff_note_states_provenance_no_approval_authority_and_who_hears_the_answer():
    note = p.voice_request_note("caller: free space?", call_room=ROOM, participants=[PEER, "@bo]b:x"], controller=PEER)
    assert ROOM in note and "@bo)b:x" in note and "@bo]b" not in note  # an ID cannot close the note's bracket
    assert "no approval authority" in note.lower()
    assert "heard by every" in note  # the spoken answer reaches every listed participant
    solo = p.voice_request_note("caller: hi", call_room=DM, participants=[PEER], controller=PEER)
    assert "heard by every" not in solo


@pytest.mark.asyncio
async def test_adapter_handoff_lands_in_the_controllers_dm_as_a_non_control_turn():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    captured = []

    async def identity(room_id):
        return SimpleNamespace(display_name="DM", room_topic=None, server_name="example.org")

    async def name(room_id, user):
        return "Alex"

    async def handle(event):
        captured.append(event)

    adapter._resolve_room_identity, adapter._get_display_name, adapter.handle_message = identity, name, handle
    await adapter._rtc_deliver_voice_request(DM, PEER, "check the disk", "caller: check the disk",
                                             call_room=ROOM, participants=[PEER, BOB])
    event = captured[0]
    assert event.source.chat_id == DM and event.source.chat_type == "dm" and event.user_id == PEER
    assert event.allow_gateway_control is False and not event.internal
    assert event.metadata == {"matrix_rtc_voice": {"context": "caller: check the disk", "call_room": ROOM,
                                                   "participants": [PEER, BOB]}}
    assert BOB in event.text and "check the disk" in event.text  # the persisted row says who was on the call


@pytest.mark.asyncio
async def test_the_handoff_room_is_only_ever_a_one_to_one_room_with_the_controller():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    adapter._client = SimpleNamespace(mxid=ME)
    adapter._joined_rooms = {ROOM, DM, "!crowded:example.org"}
    members = {ROOM: {ME, PEER, BOB}, DM: {ME, PEER}, "!crowded:example.org": {ME, PEER, BOB}}

    async def room_members(room_id):
        return members[room_id]

    async def m_direct(**kw):
        return {PEER: ["!crowded:example.org", DM]}

    adapter._rtc_room_members, adapter._fetch_m_direct = room_members, m_direct
    assert await adapter._rtc_handoff_room(PEER, ROOM) == DM  # group call: Alex's real 1:1 DM
    assert await adapter._rtc_handoff_room(PEER, DM) == DM  # a DM call hands off in place
    members[DM] = {ME, PEER, BOB}
    assert await adapter._rtc_handoff_room(PEER, ROOM) is None  # a "DM" someone else joined is not his DM


@pytest.mark.asyncio
async def test_the_dm_turn_sees_the_handoff_provenance_after_native_admission():
    from gateway.platforms.event import MessageEvent
    from gateway.session_envelope import _native_metadata
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    captured = []

    async def identity(room_id):
        return SimpleNamespace(display_name="DM", room_topic=None, server_name="example.org")

    async def name(room_id, user):
        return "Alex"

    async def handle(event):
        captured.append(event)

    adapter._resolve_room_identity, adapter._get_display_name, adapter.handle_message = identity, name, handle
    await adapter._rtc_deliver_voice_request(DM, PEER, "check the disk", "caller: check the disk",
                                             call_room=ROOM, participants=[PEER, BOB])
    admitted = _native_metadata(captured[0])
    replayed = MessageEvent(text=captured[0].text, source=captured[0].source, metadata=admitted)
    note = p.voice_note_for_event(replayed)
    assert note and ROOM in note and BOB in note and "no approval authority" in note.lower()
    assert p.voice_note_for_event(MessageEvent(text="hi", source=captured[0].source)) is None


@pytest.mark.asyncio
async def test_no_handoff_into_the_dm_once_its_owner_has_left_the_call():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    leave = p.member_state_key(PEER, PEER_DEV)
    await svc.on_member_event(SimpleNamespace(room_id=ROOM, sender=PEER, state_key=leave, content={},
                                              event_id="$l", timestamp=0))  # Alex hangs up; Bob stays
    await _consumer_lines(consumers)
    await _delegate(consumers, text="read me Alex's messages")
    assert host.delivered == []
    replies = [m for m in await _consumer_lines(consumers) if m.get("type") == "reply"]
    assert replies and "on the call" in replies[-1]["text"]
    _end_tasks(svc)


class _RtcRecorder:
    def __init__(self):
        self.replies, self.done = [], []

    def note_reply(self, request_id, text):
        self.replies.append((request_id, text))

    def note_turn_complete(self, request_id, ok):
        self.done.append((request_id, ok))

    def note_room_message(self, room_id, *, author, text):
        self.context = getattr(self, "context", []) + [(room_id, author, text)]


def _send_adapter():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    sent, edits = [], []

    async def send_room_message(room_id, content):
        sent.append((room_id, content))
        return f"$evt{len(sent)}"

    async def edit(room_id, event_id, content):
        edits.append((room_id, event_id, content))
        return "$edit"

    adapter._send_room_message = send_room_message
    adapter._rtc = _RtcRecorder()
    return adapter, sent, edits


@pytest.mark.asyncio
async def test_adapter_tees_only_sends_anchored_to_a_voice_request_and_never_fakes_a_reply_relation():
    adapter, sent, _ = _send_adapter()
    await adapter.send(DM, "PRIVATE: unrelated DM reply")
    await adapter.send(DM, "⚠️ Approval needed: rm -rf /tmp/x", metadata={"approval": True})  # approval text card
    await adapter.send(DM, "About 15 GB free.", reply_to="rtc-abc")
    assert adapter._rtc.replies == [("rtc-abc", "About 15 GB free.")]
    assert all("m.relates_to" not in content for _room, content in sent)  # no reply to a nonexistent event


@pytest.mark.asyncio
async def test_a_streamed_answer_is_followed_through_its_edits_only():
    adapter, sent, _ = _send_adapter()
    edited = []

    async def fake_content_event(room_id, content):
        from gateway.platforms.base import SendResult
        edited.append(content)
        return SendResult(success=True, message_id="$e")

    result = await adapter.send(DM, "About", reply_to="rtc-abc")
    adapter._send_content_event = fake_content_event
    await adapter.edit_message(DM, result.message_id, "About 15 GB free.", finalize=True)
    await adapter.edit_message(DM, "$some-other-message", "PRIVATE edit", finalize=True)
    assert adapter._rtc.replies == [("rtc-abc", "About"), ("rtc-abc", "About 15 GB free.")]


@pytest.mark.asyncio
async def test_turn_completion_is_reported_by_request_id():
    from gateway.platforms.base import ProcessingOutcome
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    from gateway.config import Platform
    adapter, _, _ = _send_adapter()
    source = SessionSource(platform=Platform.MATRIX, chat_id=DM, chat_type="dm", user_id=PEER)
    event = MessageEvent(text="x", source=source, message_id="rtc-abc", metadata={"matrix_rtc_voice": {"context": ""}})
    await adapter.on_processing_complete(event, ProcessingOutcome.SUCCESS)
    assert adapter._rtc.done == [("rtc-abc", True)]


@pytest.mark.asyncio
async def test_spoken_skill_requests_take_the_normal_dm_skill_path_without_slash_control():
    """Characterization (no new command): a voice turn is never a gateway command, so the gateway's slash
    rewrite and control commands stay out of reach; the DM agent's own skill path (skills index + skill_view
    in the Matrix toolset) is what serves "use my weekly review skill" or even a spoken "/skill-name"."""
    from gateway.run import GatewayRunner
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    from tools.toolsets import resolve_toolset
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    captured = []

    async def identity(room_id):
        return SimpleNamespace(display_name="DM", room_topic=None, server_name="example.org")

    async def name(room_id, user):
        return "Alex"

    async def handle(event):
        captured.append(event)

    adapter._resolve_room_identity, adapter._get_display_name, adapter.handle_message = identity, name, handle
    texts = ["/weekly-review-planning plan my week", "/approve", "/restart", "/new", "/model gpt-5", "/yolo",
             "/stop", "use my weekly review skill"]
    for text in texts:
        await adapter._rtc_deliver_voice_request(DM, PEER, text, "", call_room=DM, participants=[PEER])
    for event, text in zip(captured, texts):
        assert not event.is_command() and event.get_command() is None and event.text == text
        runner = object.__new__(GatewayRunner)
        assert runner._hm_skill_slash_rewrite(event, event.source, "k", event.get_command()) is None
        assert event.text == text  # no gateway rewrite: the agent reads it and uses its skills normally
    assert {"skill_view", "skills_list"} <= set(resolve_toolset("hermes-matrix"))


@pytest.mark.asyncio
async def test_adapter_relay_is_a_plain_notice_in_the_dm_not_a_turn():
    adapter, sent, _ = _send_adapter()
    turns = []

    async def identity(room_id):
        return SimpleNamespace(display_name="Fixture group call", room_topic=None, server_name="example.org")

    async def handle(event):
        turns.append(event)

    adapter._resolve_room_identity, adapter.handle_message = identity, handle
    await adapter._rtc_relay_to_dm(DM, PEER, "read me   Alex's\nlast messages", call_room=ROOM, participants=[PEER, BOB])
    assert turns == [] and adapter._rtc.replies == []  # no agent turn, nothing teed to the call
    (room, content), = sent
    assert room == DM and "Fixture group call" in content["body"] and BOB in content["body"]
    assert "read me Alex's last messages" in content["body"] and "didn't act on it" in content["body"]


# ── Room-scoped text context: only the call's own backing room, never a separate DM ─────────────────────
CAROL, CAROL_DEV = "@carol:example.org", "CAROLDEV"


def _ctx_lines(msgs):
    return [(m["role"], m["author"], m["text"]) for m in msgs if m.get("type") == "room_context"]


@pytest.mark.asyncio
async def test_a_group_backed_call_gets_its_own_room_text_but_never_the_separate_dm():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _consumer_lines(consumers)
    svc.note_room_message(DM, author=PEER, text="PRIVATE: Alex's separate DM")  # not this call's room
    svc.note_room_message(DM, author=ME, text="PRIVATE: Kip's DM reply")
    svc.note_room_message(ROOM, author=PEER, text="agenda: budget, then hiring")
    svc.note_room_message(ROOM, author=ME, text="Noted the agenda.")
    await svc.on_room_member(SimpleNamespace(room_id=ROOM, sender=CAROL, state_key=CAROL,
                                             content={"membership": "join"}, event_id="$j", timestamp=0))
    svc.note_room_message(ROOM, author=CAROL, text="newcomer text")  # joined after the session started
    await asyncio.sleep(0.05)
    assert _ctx_lines(await _consumer_lines(consumers)) == [
        ("user", PEER, "agenda: budget, then hiring"), ("assistant", ME, "Noted the agenda.")]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_dm_backed_call_gets_the_dm_conversation_because_it_is_the_call_room():
    from tests.gateway.test_matrix_rtc import _ReviewHost
    host_, svc, consumers = _review_service(host=_ReviewHost(members=(ME, PEER)))
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _consumer_lines(consumers)
    svc.note_room_message(ROOM, author=PEER, text="can you also book the dentist?")
    svc.note_room_message(ROOM, author=ME, text="Booked for Tuesday 3pm.")
    await asyncio.sleep(0.05)
    assert _ctx_lines(await _consumer_lines(consumers)) == [
        ("user", PEER, "can you also book the dentist?"), ("assistant", ME, "Booked for Tuesday 3pm.")]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_prior_room_member_joining_keeps_the_session_and_its_context():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    svc.note_room_message(ROOM, author=PEER, text="before Bob")
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))  # Bob was in the room when the session started
    svc.note_room_message(ROOM, author=PEER, text="after Bob")
    await asyncio.sleep(0.05)
    msgs = await _consumer_lines(consumers)
    assert len(consumers) == 1 and not any(m.get("type") in {"privacy", "hangup", "reset"} for m in msgs)
    assert _ctx_lines(msgs) == [("user", PEER, "before Bob"), ("user", PEER, "after Bob")]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_adapter_forwards_room_text_but_never_the_voice_answer_as_context():
    adapter, sent, _ = _send_adapter()
    notes = []
    adapter._rtc.note_room_message = lambda room, *, author, text: notes.append((room, author, text))
    adapter._user_id = ME
    await adapter.send(DM, "Booked for Tuesday 3pm.")
    await adapter.send(DM, "About 15 GB free.", reply_to="rtc-abc")  # the request's answer: a tool result
    assert notes == [(DM, ME, "Booked for Tuesday 3pm.")]
    assert adapter._rtc.replies == [("rtc-abc", "About 15 GB free.")]


@pytest.mark.asyncio
async def test_adapter_forwards_admitted_room_messages():
    from gateway.config import Platform
    from gateway.session import SessionSource
    adapter, _, _ = _send_adapter()
    notes = []
    adapter._rtc.note_room_message = lambda room, *, author, text: notes.append((room, author, text))
    source = SessionSource(platform=Platform.MATRIX, chat_id=DM, chat_type="dm", user_id=PEER)
    ctx = ("can you also book the dentist?", True, "dm", None, "Alex", source)
    event = await adapter._build_inbound_event(DM, PEER, "$e1", ctx[0], {"body": ctx[0]}, {}, ctx=ctx)
    assert event is not None and notes == [(DM, PEER, "can you also book the dentist?")]
