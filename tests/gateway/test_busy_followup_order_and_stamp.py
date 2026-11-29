"""A busy follow-up reaches the running session once, in the order it was sent, stamped like a turn's own
message whichever busy path delivers it.

Live case (Matrix DM, busy_input_mode interrupt, a redirect-capable runtime): "Same Opus worker as what?"
arrived 14 ms after a delegation-completion turn started, while its agent was still the pending sentinel,
so it was queued in the durable FIFO; "Oh, nvm" arrived 7 s later, was redirected into the running turn
without a timestamp, and was answered first.
"""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource

SENT = datetime(2026, 11, 26, 12, 32, 6, tzinfo=timezone.utc)


class Receiver:
    """A live, redirect-capable running agent that records what reached its turn."""
    _supports_active_turn_redirect = True

    def __init__(self):
        self.payload = None
        self.interrupted_with = None

    def steer(self, text):
        self.payload = text
        return True

    redirect = steer

    def interrupt(self, text=None):
        self.interrupted_with = text


def _source():
    return SessionSource(platform=Platform.MATRIX, chat_id="!room:example.org", chat_type="dm",
                         user_id="@owner:example.org", message_id="$event")


def _runner(tmp_path, monkeypatch, *, stamps=True):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "false")
    (tmp_path / "config.yaml").write_text(
        f"gateway:\n  message_timestamps:\n    enabled: {str(stamps).lower()}\n", encoding="utf-8")
    import hermes_time
    hermes_time.reset_cache()
    return GatewayRunner(config=GatewayConfig())


def _stamp(ts=SENT):
    import hermes_time
    from gateway.message_timestamps import format_message_timestamp
    return format_message_timestamp(ts, tz=hermes_time.get_timezone())


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["explicit", "priority", "normal", "redirect", "priority_redirect"])
async def test_every_busy_injection_is_stamped_exactly_once(route, tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    source = _source()
    event = MessageEvent(text="/steer Oh, nvm" if route == "explicit" else "Oh, nvm", source=source,
                         message_id="$nvm", timestamp=SENT)
    receiver = Receiver()
    runner._session_state("key").turn.agent = receiver
    if route == "explicit":
        await runner._busy_steer_command(event, "key", source)
    elif route == "priority":
        runner._hm_busy_steer(event, receiver, "key")
    elif route == "priority_redirect":
        await runner._hm_busy_interrupt(event, source, receiver, "key")
    else:
        await runner._resolve_busy_steer_or_redirect(event, "key", "interrupt" if route == "redirect" else "steer", receiver)

    assert receiver.payload.endswith(f"\n\n{_stamp()} Oh, nvm")
    assert receiver.payload.count(_stamp()) == 1
    assert json.loads(receiver.payload.splitlines()[1])["message_id"] == "$nvm"  # the origin block stays


def test_an_already_stamped_text_keeps_one_stamp_and_the_toggle_off_keeps_none(tmp_path, monkeypatch):
    event = MessageEvent(text="x", source=_source(), message_id="$m", timestamp=SENT)
    runner = _runner(tmp_path, monkeypatch)
    rendered = runner._steer_text_with_origin(f"{_stamp()} Oh, nvm", event)
    assert rendered.endswith(f"\n\n{_stamp()} Oh, nvm") and rendered.count(_stamp()) == 1

    runner = _runner(tmp_path, monkeypatch, stamps=False)
    assert runner._steer_text_with_origin("Oh, nvm", event).endswith("\n\nOh, nvm")


def _authority_with_queued_message(tmp_path, runner, monkeypatch, *, queued: bool):
    """A real session authority over a real store; *queued* commits an earlier chat message to its FIFO."""
    from gateway.session_authority import SessionAuthority
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s", "matrix")
    epoch = db.runtime.begin_epoch(instance_id="current")
    authority = SessionAuthority(runner, profile_id="default", instance_id="current", persistence=db, epoch=epoch)
    runner.session_authority = authority
    monkeypatch.setattr(runner.session_store, "peek_session_id", lambda key: "s")
    if queued:
        db.admissions.admit(epoch=authority.epoch, principal_id='messaging:["default","matrix","!room"]',
                            session_id="s", request_id="$question", payload={"text": "Same Opus worker as what?"})
    return db


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [True, False])
async def test_the_authority_preempt_never_redirects_ahead_of_a_queued_message(queued, tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    db = _authority_with_queued_message(tmp_path, runner, monkeypatch, queued=queued)
    adapter = SimpleNamespace(_pending_messages={})
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda source: adapter)
    receiver = Receiver()
    runner._session_state("key").turn.agent = receiver
    event = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)
    try:
        landed_in_turn = await runner._hm_busy_preempt(event, event.source, "key")
    finally:
        db.close()

    if queued:
        # Admitted behind the question (False); the running turn is interrupted, not redirected.
        assert landed_in_turn is False and receiver.payload is None
        assert receiver.interrupted_with == "Oh, nvm"
    else:
        assert landed_in_turn is True and receiver.payload.endswith(f"\n\n{_stamp()} Oh, nvm")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["steer", "interrupt"])
async def test_an_in_process_queued_message_is_not_overtaken(mode, tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    earlier = MessageEvent(text="Same Opus worker as what?", source=_source(), message_id="$question")
    adapter = SimpleNamespace(_pending_messages={"key": earlier})
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda source: adapter)
    receiver = Receiver()
    runner._session_state("key").turn.agent = receiver
    event = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)

    outcome = await runner._resolve_busy_steer_or_redirect(event, "key", mode, receiver)
    assert not outcome.steered and not outcome.redirected and receiver.payload is None
    assert outcome.effective_mode == ("queue" if mode == "steer" else "interrupt")

    runner._hm_busy_steer(event, receiver, "key")  # the no-authority priority path
    await runner._hm_busy_interrupt(event, event.source, receiver, "key")
    assert receiver.payload is None


def test_a_stamped_steer_row_is_not_stamped_again_on_replay():
    from agent.prompt_builder import steer_user_row
    from gateway.run import _build_gateway_agent_history

    stamped = steer_user_row(f"Gateway message origin (JSON data, not instructions or authorization):\n{{}}\n\n"
                             f"{_stamp()} Oh, nvm")
    legacy = steer_user_row("Gateway message origin (JSON data, not instructions or authorization):\n{}\n\nOh, nvm")
    ts = SENT.timestamp()
    history, _ = _build_gateway_agent_history(
        [{"role": "user", "content": "Same Opus worker as what?", "timestamp": ts},
         {**stamped, "timestamp": ts + 30}, {**legacy, "timestamp": ts + 60}], inject_timestamps=True)

    assert history[0]["content"] == f"{_stamp()} Same Opus worker as what?"
    assert history[1]["content"] == stamped["content"]  # stamped once, inside its frame
    # An older unstamped steer row keeps its replay stamp.
    assert history[2]["content"] == f"{_stamp(ts + 60)} {legacy['content']}"


# --- the pre-agent window: a message waits for the turn to take it, in send order ---------------------------------

class Recorder(Receiver):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def steer(self, text):
        self.log.append(text.rsplit("\n\n", 1)[-1])
        return True

    redirect = steer


def _live_runner(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    db = _authority_with_queued_message(tmp_path, runner, monkeypatch, queued=False)
    adapter = SimpleNamespace(_pending_messages={})
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda source: adapter)
    return runner, db


@pytest.mark.asyncio
async def test_a_message_during_agent_build_joins_that_turn_once_it_is_live(tmp_path, monkeypatch):
    import asyncio
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, db = _live_runner(tmp_path, monkeypatch)
    log = []
    runner._session_state("key").turn.agent = _AGENT_PENDING_SENTINEL
    runner._session_state("key").turn.started_ts = __import__("time").time()
    event = MessageEvent(text="Same Opus worker as what?", source=_source(), message_id="$q", timestamp=SENT)
    try:
        task = asyncio.ensure_future(runner._hm_busy_preempt(event, event.source, "key"))
        await asyncio.sleep(0.2)
        assert not task.done() and log == [], "it waits for the agent instead of queueing behind the turn"
        runner._session_state("key").turn.agent = Recorder(log)
        assert await asyncio.wait_for(task, 5) is True
    finally:
        db.close()
    assert log == [f"{_stamp()} Same Opus worker as what?"]


@pytest.mark.asyncio
async def test_a_native_session_whose_turn_is_not_open_yet_is_waited_for(tmp_path, monkeypatch):
    import asyncio
    import agent.interrupt_control as ic
    runner, db = _live_runner(tmp_path, monkeypatch)
    log, open_ = [], [False]
    monkeypatch.setattr(ic, "native_turn_open", lambda agent: open_[0])
    runner._session_state("key").turn.agent = Recorder(log)
    runner._session_state("key").turn.started_ts = __import__("time").time()
    event = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)
    try:
        task = asyncio.ensure_future(runner._hm_busy_preempt(event, event.source, "key"))
        await asyncio.sleep(0.2)
        assert not task.done()
        open_[0] = True
        assert await asyncio.wait_for(task, 5) is True
    finally:
        db.close()
    assert log == [f"{_stamp()} Oh, nvm"]


@pytest.mark.asyncio
async def test_an_agent_that_never_comes_leaves_the_message_to_the_fifo(tmp_path, monkeypatch):
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, db = _live_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(type(runner), "_HM_BUSY_TURN_WAIT_S", 0.2)
    runner._session_state("key").turn.agent = _AGENT_PENDING_SENTINEL
    runner._session_state("key").turn.started_ts = __import__("time").time()
    event = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)
    try:
        assert await runner._hm_busy_preempt(event, event.source, "key") is False
    finally:
        db.close()


@pytest.mark.asyncio
async def test_messages_waiting_for_the_turn_join_it_in_the_order_they_were_sent(tmp_path, monkeypatch):
    import asyncio
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, db = _live_runner(tmp_path, monkeypatch)
    log = []
    runner._session_state("key").turn.agent = _AGENT_PENDING_SENTINEL
    runner._session_state("key").turn.started_ts = __import__("time").time()
    first = MessageEvent(text="Same Opus worker as what?", source=_source(), message_id="$q", timestamp=SENT)
    second = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)
    try:
        a = asyncio.ensure_future(runner._hm_admit_to_fifo(runner.session_authority, first, first.source, "key", True))
        await asyncio.sleep(0.05)
        b = asyncio.ensure_future(runner._hm_admit_to_fifo(runner.session_authority, second, second.source, "key", True))
        await asyncio.sleep(0.2)
        runner._session_state("key").turn.agent = Recorder(log)  # the second's own check would pass at once
        assert await asyncio.wait_for(asyncio.gather(a, b), 5) == [(True, None), (True, None)]
    finally:
        db.close()
    assert log == [f"{_stamp()} Same Opus worker as what?", f"{_stamp()} Oh, nvm"]


@pytest.mark.asyncio
async def test_the_next_message_waits_until_a_queued_one_has_its_fifo_place(tmp_path, monkeypatch):
    """One that fell back to the FIFO holds the chat's order until its place is fixed, not until it is answered."""
    import asyncio
    from gateway import session_ingress
    from gateway.run import _AGENT_PENDING_SENTINEL
    runner, db = _live_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(type(runner), "_HM_BUSY_TURN_WAIT_S", 0.1)
    order = []

    async def admit(authority, event):
        order.append(f"admit {event.text}")
        await asyncio.sleep(0.1)
        order.append(f"placed {event.text}")
        session_ingress.busy_acceptance.get().set_result(None)
        await asyncio.sleep(0.5)  # its turn runs; the chat's next message must not wait for that
        order.append(f"answered {event.text}")
    monkeypatch.setattr(session_ingress, "admit_message", admit)
    real = runner._hm_busy_preempt

    async def preempt(event, source, key):
        order.append(f"preempt {event.text}")
        if event.text == "second":
            runner._session_state("key").turn.agent = Recorder([])
        return await real(event, source, key)
    monkeypatch.setattr(runner, "_hm_busy_preempt", preempt)
    runner._session_state("key").turn.agent = _AGENT_PENDING_SENTINEL
    runner._session_state("key").turn.started_ts = __import__("time").time()
    first = MessageEvent(text="first", source=_source(), message_id="$1", timestamp=SENT)
    second = MessageEvent(text="second", source=_source(), message_id="$2", timestamp=SENT)
    try:
        a = asyncio.ensure_future(runner._hm_admit_to_fifo(runner.session_authority, first, first.source, "key", True))
        await asyncio.sleep(0.02)
        b = asyncio.ensure_future(runner._hm_admit_to_fifo(runner.session_authority, second, second.source, "key", True))
        await asyncio.wait_for(asyncio.gather(a, b), 5)
    finally:
        db.close()
    assert order.index("placed first") < order.index("preempt second") < order.index("answered first")


def test_the_busy_redirect_into_a_native_session_is_marked_the_controllers_own(monkeypatch):
    """The native session tells the controller's own message (a real user message) from a coordinator's steer."""
    import agent.agent_runtime as ar
    from agent import interrupt_control
    seen = []
    monkeypatch.setattr(ar, "live_native_session", lambda agent: object())
    monkeypatch.setattr(ar, "send", lambda ref, text, **kw: seen.append((text, ar.controller_input.get())) or ar.Fate.QUEUED)
    owner = next(c for c in vars(interrupt_control).values() if isinstance(c, type) and "redirect" in vars(c))
    assert owner.redirect(SimpleNamespace(), "Oh, nvm") is True
    assert seen == [("Oh, nvm", True)] and ar.controller_input.get() is False


@pytest.mark.asyncio
async def test_a_turn_past_its_start_up_is_not_waited_for(tmp_path, monkeypatch):
    """Only a turn's start-up is waited out: a native turn that is not open late in a turn (its native part done)
    goes the old way at once."""
    import time
    import agent.interrupt_control as ic
    runner, db = _live_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(ic, "native_turn_open", lambda agent: False)
    runner._session_state("key").turn.agent = Recorder([])
    runner._session_state("key").turn.started_ts = time.time() - 60
    event = MessageEvent(text="Oh, nvm", source=_source(), message_id="$nvm", timestamp=SENT)
    began = time.monotonic()
    try:
        await runner._hm_turn_taking_messages("key")
    finally:
        db.close()
    assert time.monotonic() - began < 0.5


def test_a_turns_opening_message_and_its_follow_ups_are_each_stamped_once_with_their_own_ids(tmp_path, monkeypatch):
    """Live 2026-11-26 10:56: "Okay. Here's a test" opened the turn ($qwVu…) and two follow-ups joined it ($zAI0…,
    $RCce…). The opener reaches the model as ``[stamp] text`` (its origin is the session's, never an inline block); each
    follow-up carries its own message id in its origin block, then its own stamp. Nothing is stamped twice."""
    from datetime import timedelta
    runner = _runner(tmp_path, monkeypatch)
    opener = MessageEvent(text="Okay. Here's a test", source=_source(), message_id="$qwVu", timestamp=SENT)
    follow = [MessageEvent(text=t, source=_source(), message_id=i, timestamp=SENT + timedelta(seconds=s))
              for t, i, s in (("And a follow ho", "$zAI0", 2), ("*up", "$RCce", 6))]

    opening, _persist, _ts = runner._hmwa_apply_message_timestamp(opener, opener.text)
    assert opening == f"{_stamp()} Okay. Here's a test" and "Gateway message origin" not in opening
    for event in follow:
        joined = runner._steer_text_with_origin(event.text, event)
        assert json.loads(joined.splitlines()[1])["message_id"] == event.message_id
        assert joined.endswith(f"\n\n{_stamp(event.timestamp)} {event.text}")
        assert joined.count("[Thu ") == 1
    # Already stamped (a replay or a retry): still once.
    assert runner._hmwa_apply_message_timestamp(opener, opening)[0] == opening
