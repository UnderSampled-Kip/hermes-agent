"""Voice -> text session handoff.

GPT-Live keeps conversation; work it delegates goes to the call's backing room's normal text session, whatever
the headcount: a group-backed call to the group room (never Alex's DM), a DM-backed call to that DM. Speech in a
group-backed call is unattributed, so it is admitted as the call itself (an adapter-vouched synthetic participant,
re-checked on native admission), never as Alex, and only while every eligible call participant is authorized
in that room (room authorization holds for whoever spoke). It never carries gateway control or approval
authority; answers come back only as request-correlated tool results.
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
    def __init__(self, authorized=(PEER,), **kw):
        super().__init__(**kw)
        self._allowed_user_ids, self.delivered = set(authorized), []

    def _is_authorized_user(self, user_id, room_id=None):
        return user_id in self._allowed_user_ids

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
async def test_a_group_backed_call_sends_work_to_the_group_room_even_when_owner_is_alone():
    host = _HandoffHost()
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers)
    (d,) = host.delivered
    assert d["room"] == ROOM and d["room"] != DM and d["call_room"] == ROOM and d["participants"] == [PEER]
    assert d["attributed"] is False  # Alex being the only human does not make the speech his
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_the_same_room_session_keeps_taking_work_when_an_authorized_member_joins():
    host = _HandoffHost(authorized=(PEER, BOB))
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers, delegation_id="d-1")
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await _consumer_lines(consumers)
    svc.note_reply(host.delivered[0]["request_id"], "About 15 GB free.")  # answer of the solo-phase request
    svc.note_turn_complete(host.delivered[0]["request_id"], True)
    await _delegate(consumers, delegation_id="d-2")
    await asyncio.sleep(0.05)
    assert [(d["room"], d["attributed"], sorted(d["participants"])) for d in host.delivered] == [
        (ROOM, False, [PEER]), (ROOM, False, sorted([PEER, BOB]))]
    msgs = await _consumer_lines(consumers)
    assert [(m["text"], m["request"]) for m in msgs if m.get("type") == "reply"] == [("About 15 GB free.", "d-1")]
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_no_dispatch_while_someone_on_the_call_is_not_authorized_in_the_room():
    host = _HandoffHost(authorized=(PEER,))  # Bob is a room member, not someone Kip takes requests from
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await svc.on_member_event(_member_evt(BOB, BOB_DEV))
    await _consumer_lines(consumers)
    await _delegate(consumers, text="delete the shared drive", delegation_id="d-bob")
    assert host.delivered == [] and not svc.dispatch_authorized(ROOM)
    msgs = await _consumer_lines(consumers)
    assert [m.get("request") for m in msgs if m.get("type") == "turn_done"] == ["d-bob"]
    assert any("everyone on the call" in m["text"] for m in msgs if m.get("type") == "reply")
    leave = p.member_state_key(BOB, BOB_DEV)
    await svc.on_member_event(SimpleNamespace(room_id=ROOM, sender=BOB, state_key=leave, content={},
                                              event_id="$l", timestamp=0))
    assert svc.dispatch_authorized(ROOM)  # back to authorized participants only
    _end_tasks(svc)


@pytest.mark.asyncio
async def test_a_dm_backed_call_sends_work_to_that_dm_as_its_owner():
    from tests.gateway.test_matrix_rtc import _ReviewHost

    class _DMHost(_ReviewHost):
        delivered = []

        def _is_authorized_user(self, user_id, room_id=None):
            return user_id == PEER

        async def _rtc_deliver_voice_request(self, room_id, user_id, text, context, **call):
            self.delivered.append({"room": room_id, "user": user_id, **call})

    host = _DMHost(members=(ME, PEER))
    host_, svc, consumers = _review_service(host=host)
    await _ring(svc)
    await svc.accept(ROOM, requested_by=PEER)
    await _delegate(consumers)
    (d,) = host.delivered
    assert d["room"] == ROOM and d["user"] == PEER and d["attributed"] is True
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
        return SimpleNamespace(display_name="DM", room_topic=None, server_name="example.org", chat_type="dm")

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


# ── Adapter: routing, synthetic call principal, adapter-vouched (re)authorization ──────────────────────────
def _voice_adapter():
    from plugins.platforms.matrix.adapter import MatrixAdapter
    from tests.gateway.test_matrix_rtc import PlatformConfig_
    adapter = MatrixAdapter(PlatformConfig_(token="t", extra={"homeserver": "https://hs", "user_id": ME}))
    captured = []

    async def identity(room_id):
        return SimpleNamespace(display_name="Fixture group call", room_topic=None, server_name="example.org",
                               chat_type="dm" if room_id == DM else "room")

    async def name(room_id, user):
        return "Alex"

    async def handle(event):
        captured.append(event)

    adapter._resolve_room_identity, adapter._get_display_name, adapter.handle_message = identity, name, handle
    return adapter, captured


@pytest.mark.asyncio
async def test_adapter_admits_group_call_speech_as_the_call_never_as_owner():
    adapter, captured = _voice_adapter()
    await adapter._rtc_deliver_voice_request(ROOM, PEER, "check the disk", "caller: check the disk", call_room=ROOM,
                                             participants=[PEER, BOB], request_id="rtc-1", attributed=False)
    (event,) = captured
    src = event.source
    assert src.chat_id == ROOM and src.chat_type == "group" and src.user_id == p.call_principal(ROOM)
    assert src.user_id != PEER and event.user_id == src.user_id and src.role_authorized is True
    assert event.allow_gateway_control is False and not event.internal and event.message_id == "rtc-1"
    assert "speaker not identified" in event.text and BOB in event.text and "check the disk" in event.text
    assert event.metadata == {"matrix_rtc_voice": {"context": "caller: check the disk", "call_room": ROOM,
                                                   "participants": [PEER, BOB]}}


@pytest.mark.asyncio
async def test_adapter_admits_dm_call_speech_as_the_dm_owner():
    adapter, captured = _voice_adapter()
    await adapter._rtc_deliver_voice_request(DM, PEER, "check the disk", "", call_room=DM, participants=[PEER],
                                             request_id="rtc-2", attributed=True)
    (event,) = captured
    assert event.source.chat_type == "dm" and event.source.user_id == PEER and event.source.role_authorized is False
    assert event.text == "check the disk"


@pytest.mark.asyncio
async def test_the_call_principal_is_vouched_for_only_while_its_call_may_dispatch():
    from gateway.config import Platform
    from gateway.session import SessionSource
    adapter, _ = _voice_adapter()

    class _Rtc:
        ok = True

        def dispatch_authorized(self, room_id):
            return room_id == ROOM and self.ok

    adapter._rtc = _Rtc()
    src = lambda room, user: SessionSource(platform=Platform.MATRIX, chat_id=room, chat_type="group", user_id=user,
                                           role_authorized=True)
    assert await adapter.reauthorize_native_roles(src(ROOM, p.call_principal(ROOM))) is True
    assert await adapter.reauthorize_native_roles(src(ROOM, PEER)) is False  # not a call principal
    assert await adapter.reauthorize_native_roles(src(DM, p.call_principal(ROOM))) is False  # another room
    adapter._rtc.ok = False  # hung up, or someone unauthorized is on the call
    assert await adapter.reauthorize_native_roles(src(ROOM, p.call_principal(ROOM))) is False
    adapter._rtc = None
    assert await adapter.reauthorize_native_roles(src(ROOM, p.call_principal(ROOM))) is False


def test_core_authz_honours_the_call_principal_only_through_adapter_delegation(monkeypatch):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", PEER)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={})
    runner.adapters = {}
    src = SessionSource(platform=Platform.MATRIX, chat_id=ROOM, chat_type="group", user_id=p.call_principal(ROOM),
                        role_authorized=True)
    assert runner._is_user_authorized(src, allow_adapter_delegation=True) is True
    assert runner._is_user_authorized(src, allow_adapter_delegation=False) is False  # the allowlist never names it
    src.role_authorized = False
    assert runner._is_user_authorized(src, allow_adapter_delegation=True) is False


def test_the_note_marks_unattributed_group_speech_and_its_listeners():
    note = p.voice_request_note("caller: free space?", call_room=ROOM, participants=[PEER, "@bo]b:x"],
                                controller=p.call_principal(ROOM))
    assert ROOM in note and "@bo)b:x" in note and "@bo]b" not in note
    assert "no approval authority" in note.lower() and "not identified" in note and "heard by every" in note
    solo = p.voice_request_note("caller: hi", call_room=DM, participants=[PEER], controller=PEER)
    assert "not identified" not in solo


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


@pytest.mark.asyncio
async def test_group_call_speech_obeys_the_rooms_allowlist_gate_like_typed_text():
    adapter, captured = _voice_adapter()
    adapter._allowed_room_ids = {"!some-other-room:example.org"}  # MATRIX_ALLOWED_ROOMS without this group room
    with pytest.raises(RuntimeError):
        await adapter._rtc_deliver_voice_request(ROOM, PEER, "check the disk", "", call_room=ROOM,
                                                 participants=[PEER], request_id="rtc-3", attributed=False)
    assert captured == []
