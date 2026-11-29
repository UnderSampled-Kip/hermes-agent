"""A worker is a resumable conversation with a model route. These tests drive the real ``delegate_task``, the durable
ledger and a real SessionDB; only the model is scripted (``ScriptedAgent`` stands where ``AIAgent`` is built)."""
import json
import threading
import time
import types
import uuid
from unittest.mock import patch

import pytest

import agent.agent_runtime as agent_runtime
import tools.async_delegation as ledger
import tools.delegate_tool_registry as registry
import tools.delegate_worker as workers
from tools.delegate_mail import WorkerLease, flush_worker_events
from tools.delegate_tool import delegate_task
from tools.delegate_tool_resumable import endpoint_identity
from tools.process_registry import process_registry
from tools.process_registry_notifications import format_process_notification
from tools.registry import registry as tool_registry
from tests.fixtures.storage_seed import seed_messages, seed_session


class ScriptedRuntime(agent_runtime.AgentRuntime):
    """A native runtime's lifecycle reduced to what delegation may rely on: ``send``, ``pending_work``, ``release``."""
    name = api_mode = "scripted"
    session_attr = "_scripted_session"
    post_final_work = "runtime"

    def __init__(self):
        self.survivors, self.on_stop = [], lambda: True

    def stop_surviving_writer(self, binding):
        self.survivors.append(binding("native_id"))
        return self.on_stop()

    def eligible(self, provider, requested_provider=""):
        return True

    def pending_work(self, agent):
        return tuple(agent.pending)

    def idle_seconds(self, agent):
        return agent.silent_for

    def release(self, agent, on_closed):
        agent.on_closed = on_closed

    def send(self, agent, text, *, external=False):
        if external and agent.turn_running:
            agent.heard.append(text)
            return agent_runtime.Fate.QUEUED
        return agent_runtime.Fate.MISSED

    def close_session(self, agent):
        agent.stopped.extend(agent.pending)
        agent.pending.clear()
        agent._scripted_session = None
        if agent.on_closed is not None:
            agent.on_closed, on_closed = None, agent.on_closed
            on_closed()


class ScriptedAgent:
    """One child build. ``script`` is the world's list of turn functions, shared across rebuilds, so a test reads like
    a transcript whichever process-lifetime the child object had. The native id lives in the child's session row, as
    both runtime plugins keep it, so a rebuilt child can only find it there. What each real runtime does with that
    binding is proven in test_delegate_worker_runtimes.py and the plugins' own suites."""
    world = None

    def __init__(self, **kw):
        world = self.world
        self.kw, self.db, self.world = kw, kw["session_db"], world
        self.session_id = kw.get("session_id") or f"child-{uuid.uuid4().hex[:8]}"
        self.model, self.provider, self.base_url = kw.get("model"), kw.get("provider"), kw.get("base_url")
        self.api_mode, self.max_iterations = "scripted", kw.get("max_iterations")
        self.enabled_toolsets, self.ephemeral_system_prompt = kw.get("enabled_toolsets"), kw.get("ephemeral_system_prompt")
        self.valid_tool_names, self.tools = set(), []
        self.tool_progress_callback = kw.get("tool_progress_callback")
        self._parent_session_id, self._interrupt_requested, self._pending_steer = kw.get("parent_session_id"), False, None
        self.api_calls, self.closed, self.steers, self.last_activity = 0, False, [], time.time()
        self.interim_assistant_callback, self._native_background_publish = None, None
        self._scripted_session, self.pending, self.stopped, self.on_closed, self.silent_for = object(), [], [], None, 0.0
        self.turn_running, self.heard = False, []
        self._session_db, self._active_children, self._active_children_lock = self.db, [], threading.Lock()
        self._persist_disabled, self.persistence = False, self.db
        self.prefill_messages, self.request_overrides, self.api_key, self.disabled_toolsets = None, {}, "k", []
        seed_session(self.db, self.session_id, "subagent", model=self.model, parent_session_id=self._parent_session_id)
        world.built.append(self)

    def get_activity_summary(self):
        return {"api_call_count": self.api_calls, "current_tool": None, "last_activity_ts": self.last_activity, "max_iterations": 9}

    def _touch_activity(self, _desc=""):
        self.last_activity = time.time()
        self.world.on_wait()

    def steer(self, text):
        self._pending_steer = text
        return True

    def redirect(self, text):
        self.world.redirected.append(text)
        return True

    def _drain_pending_steer(self):
        text, self._pending_steer = self._pending_steer, None
        return text

    def interrupt(self, *_):
        self._interrupt_requested = True
        return True

    def close(self):
        self.closed = True

    def work_ends(self):
        """What a session does when its last background task ends: it closes itself and tells its release."""
        self.pending.clear()
        self._scripted_session = None
        self.on_closed()

    def run_conversation(self, user_message, task_id=None, stream_callback=None, conversation_history=None):
        world = self.world
        self._scripted_session = self._scripted_session or object()
        assert agent_runtime.begin_runtime_turn(self, agent_runtime.get_runtime("scripted")), "a second writer"
        self._interrupt_requested, self.turn_running = False, True
        try:
            return self._scripted_turn(user_message, task_id, conversation_history)
        finally:
            self.turn_running = False
            agent_runtime.end_runtime_turn(self)

    def _scripted_turn(self, user_message, task_id, conversation_history):
        world = self.world
        world.turns.append(types.SimpleNamespace(child=self, message=user_message, history=conversation_history,
                                                 task_id=task_id, cwd=getattr(self, "session_cwd", None)))
        seed_messages(self.db, self.session_id, {"role": "user", "content": user_message})
        self.api_calls += 1
        native = self.db.sessions.get_model_config_value(self.session_id, "native_id")
        if not native:
            native = f"native-{self.session_id}"
            self.db.sessions.patch_model_config(self.session_id, {"native_id": native})
        world.native_ids.append(native)
        turn = world.script.pop(0)
        answer = turn(self, user_message) if callable(turn) else turn
        if isinstance(answer, dict):
            return answer
        seed_messages(self.db, self.session_id, {"role": "assistant", "content": answer})
        turn_rows = [{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}]
        return {"final_response": answer, "completed": True, "api_calls": 1, "messages": (conversation_history or []) + turn_rows}


class Parent:
    """What ``delegate_task`` reads off a conversation's agent."""
    _delegate_depth = 0
    model, provider, base_url, api_key, api_mode = "parent-model", "anthropic", "https://parent", "k", "chat_completions"
    enabled_toolsets, disabled_toolsets, valid_tool_names = ["terminal", "file", "delegation"], [], {"terminal"}
    _interrupt_requested = False

    def __init__(self, db, session_id="parent-1"):
        seed_session(db, session_id, "cli")
        self._session_db, self.persistence, self.session_id, self._active_children = db, db, session_id, []
        self._active_children_lock = threading.Lock()
        self.prefill_messages, self.request_overrides = None, {}


class World:
    def __init__(self, db):
        self.db, self.parent = db, Parent(db)
        self.built, self.turns, self.native_ids, self.script = [], [], [], []
        self.on_wait, self.redirected = (lambda: None), []

    def spawn(self, *script, **task):
        self.script.extend(script)
        return json.loads(delegate_task(tasks=[{"goal": "write the report", **task}], background=True, parent_agent=self.parent))

    def act(self, action, sid=None, message=None, **kw):
        return json.loads(delegate_task(action=action, subagent_id=sid, message=message, background=True,
                                        parent_agent=self.parent, **kw))

    def message(self, sid, text, *script):
        self.script.extend(script)
        return self.act("message", sid, text)

    def events(self, *, block=True):
        """Drain the wake queue the gateway reads; ``block`` waits for the next one."""
        out, deadline = [], time.time() + (10 if block else 0)
        while time.time() < deadline or not process_registry.completion_queue.empty():
            if not process_registry.completion_queue.empty():
                out.append(process_registry.completion_queue.get_nowait())
                block = False
                deadline = time.time() + 0.05
            elif not block:
                break
            else:
                time.sleep(0.01)
        return out

    def result(self):
        """The next turn-ending wake's single entry."""
        return next(e for e in self.events() if "results" in e)["results"][0]

    def said(self):
        """The next worker messages: an earlier test's late event can sit ahead of them in this shared queue."""
        deadline = time.time() + 10
        while time.time() < deadline:
            mail = [e for e in self.events() if e.get("type") == "worker_message"]
            if mail:
                return mail
        return []

    def finals(self, count):
        out, deadline = [], time.time() + 10
        while len(out) < count and time.time() < deadline:
            out += [e["results"][0]["summary"] for e in self.events(block=False) if "results" in e]
            time.sleep(0.01)
        return out

    def worker(self, sid):
        return next(w for w in self.act("list")["workers"] if w["subagent_id"] == sid)

    def restart(self):
        """A process exit: everything in memory goes, state.db stays, and the conversation gets a new agent object."""
        ledger._reset_for_tests()
        with registry._active_subagents_lock:
            registry._active_subagents.clear()
            registry._recent_subagents.clear()
        workers._parked.clear()
        workers._stopping = False
        with agent_runtime._lifecycle_lock:
            agent_runtime._released.clear()
        self.parent = Parent(self.db, self.parent.session_id)


@pytest.fixture(scope="module")
def shared_db(tmp_path_factory):
    """One store per module: creating one is the slowest thing these tests would do."""
    from persistence_assembly import open_persistence, profile_scope
    home = tmp_path_factory.mktemp("workers")
    db = open_persistence(profile_scope(home=home))
    db.ready()
    yield db
    db.close()


def _settled_units():
    """A unit still finishing would land its completion in the next test's queue, read there as that test's own final."""
    deadline = time.time() + 5
    while ledger.active_count() and time.time() < deadline:
        time.sleep(0.01)


@pytest.fixture
def one(shared_db, monkeypatch):
    monkeypatch.setitem(agent_runtime._REGISTRY, "scripted", ScriptedRuntime())
    monkeypatch.setenv("HERMES_HOME", str(shared_db.scope.profile_dir))
    with ledger._DB_LOCK, workers._transaction() as conn:
        conn.execute("DELETE FROM delegation_workers")
        conn.execute("DELETE FROM async_delegations")
    w = World(shared_db)
    ScriptedAgent.world = w
    w.creds = {"provider": "anthropic", "base_url": "https://api.example/v1", "api_key": "secret-key", "api_mode": "x",
               "model": "route-model"}
    with patch("run_agent.AIAgent", ScriptedAgent), \
            patch("tools.delegate_tool_config._load_config", return_value={"max_iterations": 9, "max_spawn_depth": 3}), \
            patch("tools.delegate_tool._get_max_spawn_depth", return_value=3), \
            patch("tools.delegate_tool_routes._resolve_delegation_credentials",
                  side_effect=lambda cfg, parent: {**w.creds, **({"model": cfg["model"]} if cfg.get("model") else {})}), \
            patch("tools.delegate_tool._resolve_child_runtime", side_effect=lambda *a, **k: {
                "model": k.get("model") or "route-model", "provider": k.get("override_provider"),
                "base_url": k.get("override_base_url"), "api_key": k.get("override_api_key") or "secret-key",
                "api_mode": k.get("override_api_mode")}), \
            patch("tools.delegate_tool_dispatch._resolve_async_wake_sid", return_value=""), \
            patch("tools.delegate_tool_dispatch._resolve_async_session_key", return_value=("agent:main:x", "")):
        yield w
    _settled_units()
    w.restart()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


# -- one concept ---------------------------------------------------------------------------------------------------

def test_a_one_shot_is_just_a_worker_nobody_continues(one):
    sid = one.spawn("done")["subagent_ids"][0]
    entry = one.result()
    assert entry["status"] == "completed" and entry["summary"] == "done"
    assert entry["subagent_id"] == sid and one.worker(sid)["state"] == "idle"
    assert one.built[0].closed, "an idle worker holds no process"
    assert ledger.active_count() == 0


def test_a_reply_resumes_the_same_conversation_with_only_the_new_message(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    answer = one.message(sid, "and the appendix?", "second")
    assert answer["fate"] == "queued" and answer["turn"] == 2 and answer["subagent_id"] == sid
    entry = one.result()
    assert entry["summary"] == "second" and entry["subagent_id"] == sid
    follow_up = one.turns[-1]
    assert follow_up.child is not one.built[0], "a rebuild: nothing was kept alive between turns"
    assert follow_up.child.session_id == one.built[0].session_id and one.native_ids[0] == one.native_ids[1]
    assert follow_up.message == "and the appendix?"
    assert [m["content"] for m in follow_up.history][:2] == ["write the report", "first"]
    assert one.worker(sid)["mail"][-1]["fate"] == "delivered"


def test_a_reply_counts_as_delivered_once_its_turn_holds_it_and_missed_if_it_never_did(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    seen = []
    one.message(sid, "second", lambda child, _: seen.append(one.worker(sid)["mail"][-1]["fate"]) or "done")
    one.result()
    assert seen == ["delivered"]
    with patch("tools.delegate_tool._run_single_child", side_effect=RuntimeError("no turn")):
        one.message(sid, "third")
        one.events()
    assert one.worker(sid)["mail"][-1]["fate"] == "missed" and one.worker(sid)["outcome"] == "failed"


def test_a_worker_survives_a_restart_and_resumes_the_same_native_session(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    one.restart()
    assert one.worker(sid)["state"] == "idle"
    one.message(sid, "go on", "second")
    assert one.result()["summary"] == "second"
    assert one.native_ids[0] == one.native_ids[1]


def test_a_turn_a_dead_process_was_running_is_lost_not_completed_and_can_be_resumed(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    with ledger._DB_LOCK, workers._transaction() as conn:  # as the row stands when its process dies inside a turn
        conn.execute("UPDATE delegation_workers SET state='running', owner_pid=999999, owner_started_at=NULL WHERE worker_id=?", (sid,))
    ledger.recover_abandoned_delegations()
    worker = one.worker(sid)
    assert (worker["state"], worker["outcome"]) == ("idle", "lost")
    one.message(sid, "where were we?", "resumed")
    one.result()
    assert "lost when its process ended" in one.turns[-1].message and "where were we?" in one.turns[-1].message


def test_the_unit_a_dead_process_was_running_tells_the_parent_its_workers_can_go_on(one):
    sid, release = _running(one)
    with ledger._DB_LOCK, workers._transaction() as conn:
        conn.execute("UPDATE async_delegations SET owner_pid=999999, owner_started_at=NULL")
    ledger.recover_abandoned_delegations()
    with ledger._DB_LOCK, workers._transaction() as conn:
        event = json.loads(conn.execute("SELECT event_json FROM async_delegations WHERE state='unknown'").fetchone()[0])
    text = format_process_notification(event)
    assert sid in text and "action='message'" in text
    release.set()


def test_a_late_settle_of_a_lost_turn_never_overwrites_the_turn_after_it(one):
    from tools.delegate_worker import settle_worker
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    one.message(sid, "go on", "second")
    one.result()
    stale = one.built[0]  # the first turn's child, still at turn 1
    settle_worker(stale, {"status": "failed", "error": "late"})
    assert one.worker(sid)["outcome"] == "final"


def test_a_turn_a_live_process_owns_is_left_alone(one):
    sid, release = _running(one)
    ledger.recover_abandoned_delegations()
    assert one.worker(sid)["state"] == "running"
    release.set()


def test_only_one_of_two_replies_starts_the_next_turn(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    gate = threading.Event()
    one.script.append(lambda child, _: gate.wait(10) and "second")
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(one.act("message", sid, "hi"))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate.set()
    assert sorted(a.get("turn") or 0 for a in answers)[-1] == 2
    assert sum(a.get("started_turn", False) for a in answers) == 1
    one.result()
    assert len(one.turns) == 2


def test_a_worker_of_another_conversation_is_not_yours(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    one.parent = Parent(one.db, "someone-else")
    assert "error" in one.act("message", sid, "hi")
    assert one.act("list")["workers"] == []


# -- message fate --------------------------------------------------------------------------------------------------

def _running(one, *turns):
    """A worker inside its turn: returns ``(sid, release)``."""
    entered, release = threading.Event(), threading.Event()

    def turn(child, _):
        entered.set()
        release.wait(10)
        return turns[0](child) if turns else "finished"
    sid = one.spawn(turn)["subagent_ids"][0]
    assert entered.wait(10)
    return sid, release


def test_a_message_to_a_running_worker_is_steered_and_its_fate_is_true(one):
    sid, release = _running(one, lambda child: "finished without reading it")
    answer = one.act("message", sid, "use postgres")
    assert answer["fate"] == "queued" and "started_turn" not in answer
    assert one.worker(sid)["mail"][-1]["fate"] == "queued"
    release.set()
    entry = one.result()
    assert entry["missed_steer"] == "use postgres"
    assert one.worker(sid)["mail"][-1]["fate"] == "missed"


def test_a_steer_the_turn_took_settles_delivered(one):
    sid, release = _running(one, lambda child: child._drain_pending_steer() and "took it")
    one.act("message", sid, "use postgres")
    release.set()
    one.result()
    assert one.worker(sid)["mail"][-1]["fate"] == "delivered"


def test_a_redirect_cuts_the_model_request_rather_than_waiting_for_a_boundary(one):
    sid, release = _running(one)
    answer = one.act("message", sid, "stop, wrong repo", redirect=True)
    assert answer["fate"] == "delivered" and one.redirected == ["stop, wrong repo"]
    release.set()


def test_a_message_to_a_finishing_worker_is_reported_missed_not_lost(one):
    sid, release = _running(one)
    with registry._active_subagents_lock:
        registry._active_subagents[sid]["accepting_steer"] = False
    answer = one.act("message", sid, "too late")
    assert answer["fate"] == "missed" and "resend" in answer["note"]
    release.set()


def test_stop_ends_the_turn_but_keeps_the_worker_and_close_retires_it(one):
    sid = one.spawn({"final_response": "partial", "interrupted": True, "completed": False, "api_calls": 1, "messages": []})["subagent_ids"][0]
    assert one.result()["status"] == "interrupted"
    assert one.worker(sid)["outcome"] == "interrupted"
    one.message(sid, "carry on", "done")
    one.result()
    assert "was interrupted" in one.turns[-1].message
    assert one.act("close", sid)["state"] == "closed"
    assert "closed" in one.act("message", sid, "hi")["error"]
    assert sid not in [w["subagent_id"] for w in one.act("list")["workers"]]


def _move_route(one):
    """Live config now sends the worker's route to another endpoint, with that endpoint's own model and key."""
    one.creds = {**one.creds, "base_url": "https://elsewhere/v1", "model": "elsewhere-model", "api_key": "elsewhere-key"}


def _session_route(one, session_id):
    row = one.db.sessions.get(session_id)
    config = {key: one.db.sessions.get_model_config_value(session_id, key) for key in ("model", "provider", "base_url")}
    return config, (row.billing_provider, row.billing_base_url)


def test_a_moved_route_continues_the_conversation_on_the_live_route(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    first = one.built[0]
    _move_route(one)
    answer = one.message(sid, "go on", "second")
    assert answer["fate"] == "queued" and answer["turn"] == 2
    assert one.result()["summary"] == "second"
    child = one.turns[-1].child
    assert child is not first and child.session_id == first.session_id, "the same Hermes session, rebuilt"
    assert [m["content"] for m in one.turns[-1].history][:2] == ["write the report", "first"]
    assert (child.model, child.base_url, child.kw["api_key"]) == ("elsewhere-model", "https://elsewhere/v1", "elsewhere-key")
    assert _scripted().survivors == [one.native_ids[0]], "the runtime it left was asked to let go first"
    # The session and the worker row name the live route, so the next turn is no move at all.
    assert _session_route(one, child.session_id) == (
        {"model": "elsewhere-model", "provider": "anthropic", "base_url": "https://elsewhere/v1"},
        ("anthropic", "https://elsewhere/v1"))
    spec = workers.get_worker(sid).spec
    assert (spec["model"], spec["endpoint"]) == (
        "elsewhere-model", list(endpoint_identity("anthropic", "https://elsewhere/v1")))
    one.message(sid, "more", "third")
    assert one.result()["summary"] == "third"
    assert one.turns[-1].child.model == "elsewhere-model" and len(_scripted().survivors) == 1


def test_an_unmoved_worker_keeps_its_own_model_when_its_route_names_another(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    one.creds = {**one.creds, "model": "newer-model"}
    one.message(sid, "go on", "second")
    one.result()
    assert one.turns[-1].child.model == "route-model" and _scripted().survivors == []


def test_a_moved_route_whose_old_writer_may_still_run_refuses_and_keeps_the_worker(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    _scripted().on_stop = lambda: False
    _move_route(one)
    assert "may still be running" in one.act("message", sid, "hi")["error"]
    worker = one.worker(sid)
    assert (worker["state"], worker["turn"], worker["mail"][-1]["fate"]) == ("idle", 1, "missed")
    assert workers.get_worker(sid).spec["endpoint"] == list(endpoint_identity("anthropic", "https://api.example/v1"))
    assert one.built[-1].closed, "the child built for the move holds nothing"


def test_a_compressed_worker_moves_from_its_tip(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    first = one.built[0].session_id
    tip = f"{first}-tip"
    marker = {"_delegate_from": one.parent.session_id}
    one.db.sessions.patch_model_config(first, marker)
    one.db.sessions.end(first, "compression")
    seed_session(one.db, tip, "subagent", model="route-model", parent_session_id=first)
    one.db.sessions.patch_model_config(tip, {**marker, "native_id": "native-tip"})
    seed_messages(one.db, tip, {"role": "user", "content": "summary of the first segment"})
    _move_route(one)
    one.message(sid, "go on", "from the tip")
    assert one.result()["summary"] == "from the tip"
    assert one.turns[-1].child.session_id == tip
    assert [m["content"] for m in one.turns[-1].history] == ["summary of the first segment"]
    assert _scripted().survivors == ["native-tip"]
    assert _session_route(one, tip)[1] == ("anthropic", "https://elsewhere/v1")


def test_no_credential_is_stored_with_a_worker(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    _move_route(one)
    one.message(sid, "go on", "second")
    one.result()
    with ledger._DB_LOCK, workers._transaction() as conn:
        stored = json.dumps(conn.execute("SELECT * FROM delegation_workers").fetchall())
    assert "secret-key" not in stored and "elsewhere-key" not in stored
    assert "elsewhere-key" not in json.dumps(one.db.sessions.get(one.built[-1].session_id).as_session_row())


def test_a_continued_turn_reports_only_its_own_tool_calls(one):
    def used_a_tool(child, message):
        calls = [{"id": "1", "function": {"name": "terminal", "arguments": "{}"}}]
        return {"final_response": "ran it", "completed": True, "api_calls": 1, "messages": [
            {"role": "user", "content": message}, {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "1", "content": "ok"}, {"role": "assistant", "content": "ran it"}]}
    sid = one.spawn(used_a_tool)["subagent_ids"][0]
    assert len(one.result()["tool_trace"]) == 1
    seed_messages(one.db, one.built[0].session_id, {"role": "assistant", "content": "ran it"})
    earlier = {"role": "assistant", "content": "", "tool_calls": [{"id": "9", "function": {"name": "terminal", "arguments": "{}"}}]}
    one.message(sid, "anything else?", lambda child, m: {
        "final_response": "no", "completed": True, "api_calls": 1,
        "messages": [earlier] * len(one.turns[-1].history) + [{"role": "user", "content": m}, {"role": "assistant", "content": "no"}]})
    assert one.result()["tool_trace"] == []


# -- on demand, bounded --------------------------------------------------------------------------------------------

def test_continue_is_the_message_verb_under_upstreams_name(one):
    sid = one.spawn("done")["subagent_ids"][0]
    one.result()
    one.script.append("again")
    assert one.act("continue", sid, "go on")["started_turn"] is True
    assert one.result()["summary"] == "again"


def test_a_compressed_worker_continues_from_its_tip_and_never_an_older_segment(one):
    """The real rotation shape: the continuation inherits the delegated marker, which the stock chain walk skips."""
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    first = next(t.child.session_id for t in one.turns)
    tip = f"{first}-tip"
    marker = {"_delegate_from": one.parent.session_id}
    one.db.sessions.patch_model_config(first, marker)
    one.db.sessions.end(first, "compression")
    seed_session(one.db, tip, "subagent", model="route-model", parent_session_id=first)
    one.db.sessions.patch_model_config(tip, marker)
    seed_messages(one.db, tip, {"role": "user", "content": "summary of the first segment"})
    one.message(sid, "go on", "from the tip")
    assert one.result()["summary"] == "from the tip"
    assert one.turns[-1].child.session_id == tip
    assert [m["content"] for m in one.turns[-1].history] == ["summary of the first segment"]


def test_a_compressed_worker_whose_tip_is_missing_refuses_rather_than_lose_work(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    one.db.sessions.end(one.turns[0].child.session_id, "compression")
    assert "no saved transcript" in one.act("message", sid, "go on")["error"]
    assert one.worker(sid)["state"] == "idle"


# -- upward: what a worker says reaches its controller -----------------------------------------------------------------

def _mail(events):
    return [e for e in events if e.get("type") == "worker_message"]


def test_commentary_goes_up_verbatim_and_in_order_before_the_final(one):
    def talking(child, _message):
        child.interim_assistant_callback("reading the tree")
        child.interim_assistant_callback("two failures, both in  the parser\n  with this indentation")
        return "fixed"
    sid = one.spawn(talking)["subagent_ids"][0]
    events = one.events()
    while not any("results" in e for e in events):
        events += one.events()
    said = [format_process_notification(e) for e in _mail(events)]
    assert [line.split("\n", 1)[1] for line in said] == [
        "reading the tree", "two failures, both in  the parser\n  with this indentation"]
    assert all(sid in line for line in said)
    assert [e["type"] for e in events][-1] == "async_delegation"
    assert {e["parent_session_id"] for e in _mail(events)} == {one.parent.session_id}


def test_a_worker_whose_commentary_the_user_hid_still_reaches_its_controller(one):
    """``display.show_commentary`` is what a person sees; a controller reads every word that was paid for."""
    seen = []
    one.spawn(lambda child, _m: seen.append(child.show_commentary) or "done")
    one.result()
    assert seen == [True]


def test_a_native_background_result_goes_up_to_the_controller(one):
    published = []

    def launching(child, _message):
        published.append(child._native_background_publish(
            {"kind": "agent_task", "task_id": "t-7", "text": "ran the suite: 3 failed", "task_status": "completed"}))
        return "launched it"
    one.spawn(launching)
    said = one.said()
    assert published == [True]
    assert "t-7" in said[0]["text"] and said[0]["text"].endswith("ran the suite: 3 failed")


@pytest.mark.parametrize("wakes", [True, False])
def test_worker_commentary_wakes_gates_commentary_and_nothing_else(one, wakes):
    """``delegation.worker_commentary_wakes: false``: commentary neither reaches nor wakes the controller. The final (a
    question is just a final), the worker's approval route and its native background results still go up."""
    seen = {}

    def talking(child, _message):
        lease = child._native_background_lease_factory()
        seen["asks"] = isinstance(lease, WorkerLease) and lease.valid()
        if child.interim_assistant_callback is not None:
            child.interim_assistant_callback("reading the tree")
        seen["published"] = child._native_background_publish(
            {"kind": "agent_task", "task_id": "t-7", "text": "ran the suite: 3 failed", "task_status": "completed"})
        return "Should I fix the parser too?"
    cfg = {"max_iterations": 9, "max_spawn_depth": 3, "worker_commentary_wakes": wakes}
    with patch("tools.delegate_tool_config._load_config", return_value=cfg):
        one.spawn(talking)
        events = one.events()
        while not any("results" in e for e in events):
            events += one.events()
    mail = [e["text"] for e in _mail(events)]
    assert any("reading the tree" in text for text in mail) is wakes
    assert seen == {"asks": True, "published": True}
    assert any(text.endswith("ran the suite: 3 failed") for text in mail)
    assert next(e for e in events if "results" in e)["results"][0]["summary"] == "Should I fix the parser too?"


def test_secrets_are_scrubbed_from_commentary_as_from_finals(one):
    def leaking(child, _message):
        child.interim_assistant_callback("token sk-ant-api03-" + "a" * 40)
        return "done"
    one.spawn(leaking)
    with patch.dict("os.environ", {}, clear=False):
        said = _mail(one.events())
    assert said and "a" * 40 not in said[0]["text"]


def test_a_child_that_is_no_worker_has_no_mailbox(one):
    """An internal caller's explicit route (/review): the person watching it reads it, and its model is not woken."""
    one.script.append(lambda child, _m: "done" if child.interim_assistant_callback is None else "had a mailbox")
    delegate_task(tasks=[{"goal": "review"}], background=True, parent_agent=one.parent,
                  credentials_cfg={"provider": "anthropic", "model": "m"})
    assert one.result()["summary"] == "done"


def test_a_child_joined_in_the_tool_call_has_no_mailbox(one):
    """Nothing could read it: its controller is blocked in this call, and the final comes back as the tool result."""
    with patch("tools.delegate_tool_dispatch._resolve_async_wake_sid", return_value=None):
        reply = one.spawn(lambda child, _m: "done" if child.interim_assistant_callback is None else "had a mailbox")
    assert reply["results"][0]["summary"] == "done"


# -- a final releases: the worker parks until its work ends ---------------------------------------------------------------

def _with_work(task="task-1"):
    return lambda child, _message: child.pending.append(task) or "done, work still running"


def _state(one, sid, wanted):
    deadline = time.time() + 5
    while workers.get_worker(sid).state != wanted and time.time() < deadline:
        time.sleep(0.01)
    return workers.get_worker(sid).state


def test_a_final_parks_a_worker_with_work_running_and_it_closes_when_the_work_ends(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    assert one.result()["summary"] == "done, work still running"
    child = one.built[0]
    view = one.worker(sid)
    assert view["state"] == "draining" and view["pending"] == ["task-1"] and not child.closed
    child.work_ends()
    assert _state(one, sid, "idle") == "idle"
    assert child.closed and child.stopped == []


def test_a_final_with_nothing_running_closes_at_once(one):
    sid = one.spawn("done")["subagent_ids"][0]
    one.result()
    assert one.worker(sid)["state"] == "idle" and one.built[0].closed


def test_a_message_to_a_draining_worker_reaches_the_live_child_never_a_second_writer(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    reply = one.message(sid, "and then?", "carried on")
    assert reply["started_turn"] is True and reply["turn"] == 2
    assert one.result()["summary"] == "carried on"
    assert len(one.built) == 1 and one.turns[-1].child is one.built[0]
    assert not one.built[0].closed and _state(one, sid, "draining") == "draining"
    one.built[0].work_ends()


def test_work_ending_as_a_reply_takes_the_child_does_not_close_it(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    child, entry, closed_mid_turn = one.built[0], workers._parked[sid], []

    def turn(_child, _message):
        entry.session_closed = True  # the release watcher, past its own check, loses the race to the reply
        workers._close_if_done(sid, entry)
        closed_mid_turn.append(child.closed)
        return "carried on"
    one.message(sid, "and then?", turn)
    one.result()
    assert closed_mid_turn == [False]
    child.pending.clear()
    agent_runtime.stop_released(child)


def test_a_worker_that_went_back_to_work_parks_again_and_still_closes(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    one.message(sid, "more", _with_work("task-2"))
    one.result()
    child = one.built[0]
    assert child.pending == ["task-1", "task-2"] and _state(one, sid, "draining") == "draining"
    child.work_ends()
    assert _state(one, sid, "idle") == "idle" and child.closed


def test_stop_reaches_a_draining_worker_and_it_stays_resumable(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    assert one.act("stop", sid)["state"] == "idle"
    assert one.built[0].stopped == ["task-1"] and one.built[0].closed
    one.message(sid, "again", "resumed")
    assert one.result()["summary"] == "resumed"


def test_close_ends_a_draining_worker_for_good(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    one.act("close", sid)
    assert one.built[0].stopped == ["task-1"] and workers.get_worker(sid).state == "closed"
    assert "closed" in one.act("message", sid, "again")["error"]


def test_a_silent_worker_is_reported_to_an_idle_controller_and_nothing_is_stopped(one, monkeypatch):
    monkeypatch.setattr(agent_runtime, "INACTIVITY_REPORT_S", 0.05)
    sid = one.spawn(lambda child, _m: setattr(child, "silent_for", 60.0) or child.pending.append("t") or "done")["subagent_ids"][0]
    said = one.said()
    assert sid in said[0]["text"] and "silent" in said[0]["text"]
    assert workers.get_worker(sid).state == "draining" and one.built[0].stopped == []
    one.built[0].work_ends()


def test_a_draining_worker_whose_process_died_tells_its_controller_and_its_next_turn(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    one.restart()
    workers.reconcile_workers(lambda _pid, _started: False)
    told = one.said()
    assert "task-1" in told[0]["text"] and sid in told[0]["text"]
    assert one.worker(sid)["state"] == "idle" and one.worker(sid)["outcome"] == "pending_work"
    one.message(sid, "where were we", "back")
    one.result()
    assert "task-1" in one.turns[-1].message and one.turns[-1].message.endswith("where were we")


def _scripted():
    return agent_runtime._REGISTRY["scripted"]


def test_a_dead_processs_survivor_is_stopped_before_its_worker_can_be_resumed(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    native = one.built[0].db.sessions.get_model_config_value(one.built[0].session_id, "native_id")
    one.restart()
    states = []
    _scripted().on_stop = lambda: states.append(workers.get_worker(sid).state) or True
    workers.reconcile_workers(lambda _pid, _started: False)
    assert _scripted().survivors == [native] and states == ["draining"]
    assert "stopped when its process ended" in one.said()[0]["text"]


def test_a_worker_whose_process_lives_is_left_alone(one):
    one.spawn(_with_work())
    one.result()
    workers.reconcile_workers(lambda _pid, _started: True)
    assert _scripted().survivors == []
    one.built[0].work_ends()


def test_work_that_could_not_be_stopped_is_not_called_stopped(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    one.restart()
    _scripted().on_stop = lambda: False
    workers.reconcile_workers(lambda _pid, _started: False)
    text = one.said()[0]["text"]
    assert "may still be running" in text and "task-1" in text and "stopped" not in text
    assert one.worker(sid)["state"] == "idle"  # its next turn looks again, and is refused while it still runs


def test_a_runtime_that_fails_does_not_end_recovery(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    one.restart()

    def boom():
        raise RuntimeError("no")
    _scripted().on_stop = boom
    workers.reconcile_workers(lambda _pid, _started: False)
    assert "may still be running" in one.said()[0]["text"] and one.worker(sid)["state"] == "idle"


def test_a_graceful_stop_reports_draining_work_as_a_crash_does(one):
    """Nobody can be told while a gateway stops, so the row stays for the next boot, which can."""
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    workers.process_stopping()
    agent_runtime.close_released_runtimes()
    assert one.built[0].closed and workers.get_worker(sid).state == "draining"
    one.restart()
    workers.reconcile_workers(lambda _pid, _started: False)
    assert "task-1" in one.said()[0]["text"]
    assert one.worker(sid)["outcome"] == "pending_work"


def test_a_parked_workers_background_work_keeps_a_lease_until_the_worker_closes(one):
    sid = one.spawn(_with_work())["subagent_ids"][0]
    one.result()
    child = one.built[0]
    lease = child._native_background_lease_factory()
    assert lease.valid() and sid in lease.route
    child.work_ends()
    assert _state(one, sid, "idle") == "idle"
    assert not lease.valid()


# -- a unit's plugin-owned state (its approval route) lasts as long as the work that asks through it ---------------------

def _ended(monkeypatch):
    ends = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **fields: ends.append(fields["delegation_id"])
                        if name == "background_delegation_end" else None)
    return ends


def test_a_units_end_waits_for_the_child_a_final_parked(one, monkeypatch):
    ends = _ended(monkeypatch)
    spawned = one.spawn(_with_work())
    sid = spawned["subagent_ids"][0]
    one.result()
    assert ends == []
    one.built[0].work_ends()
    _state(one, sid, "idle")
    assert ends == [spawned["delegation_id"]]


def test_a_unit_with_nothing_left_running_ends_at_its_final(one, monkeypatch):
    ends = _ended(monkeypatch)
    spawned = one.spawn("done")
    one.result()
    assert ends == [spawned["delegation_id"]]


def test_a_units_end_outlasts_the_workers_later_turns(one, monkeypatch):
    """Work launched in turn 1 still asks through turn 1's route while turn 2 runs, so both end with the child."""
    ends = _ended(monkeypatch)
    spawned = one.spawn(_with_work())
    sid = spawned["subagent_ids"][0]
    one.result()
    second = one.message(sid, "carry on", "second answer")
    one.result()
    assert ends == []
    one.built[0].work_ends()
    _state(one, sid, "idle")
    assert set(ends) == {spawned["delegation_id"], second["delegation_id"]} and len(ends) == 2


def test_a_unit_of_several_workers_ends_with_the_last_of_them(monkeypatch):
    monkeypatch.setitem(workers._parked, "first", object())
    monkeypatch.setitem(workers._parked, "second", object())
    ended = []
    workers.after_workers_close(["first", "second"], lambda: ended.append(True))
    workers.child_closed(types.SimpleNamespace(_delegate_worker_id="first"))
    assert ended == []
    workers.child_closed(types.SimpleNamespace(_delegate_worker_id="second"))
    assert ended == [True]


def test_a_held_units_end_runs_when_a_later_turn_closes_the_child_without_a_final(one, monkeypatch):
    ends = _ended(monkeypatch)
    spawned = one.spawn(_with_work())
    sid = spawned["subagent_ids"][0]
    one.result()
    one.message(sid, "carry on", lambda child, _text: {"final_response": "", "interrupted": True, "completed": False,
                                                       "api_calls": 1, "messages": []})
    one.result()
    _state(one, sid, "idle")
    assert spawned["delegation_id"] in ends


# -- every level: a worker controls its own background workers ---------------------------------------------------------

def _below(one, controller, *script):
    one.script.extend(script)
    return json.loads(delegate_task(tasks=[{"goal": "sub task"}], background=True, parent_agent=controller))


def _until(done):
    deadline = time.time() + 10
    while not done() and time.time() < deadline:
        time.sleep(0.01)
    assert done()


def _flush_until(done):
    deadline = time.time() + 10
    while not done() and time.time() < deadline:
        flush_worker_events(process_registry.completion_queue)
        time.sleep(0.01)
    assert done()


def test_the_model_facing_path_dispatches_in_the_background_at_every_depth(one):
    def controlling(child, _message):
        one.script.append("sub final")
        dispatched.update(json.loads(tool_registry.dispatch(
            "delegate_task", {"tasks": [{"goal": "sub task"}]}, parent_agent=child)))
        return "dispatched"
    dispatched = {}
    one.spawn(controlling)
    one.result()
    assert dispatched["status"] == "dispatched" and dispatched["mode"] == "background"
    _flush_until(lambda: len(one.turns) >= 2)


def test_a_workers_own_worker_reaches_it_inside_its_running_turn(one):
    release = threading.Event()

    def controlling(child, _message):
        _below(one, child, lambda sub, _m: sub.interim_assistant_callback("halfway there") and "sub final")
        release.wait(10)
        return "mine"
    one.spawn(controlling)
    _flush_until(lambda: len(one.built) == 2 and any("sub final" in text for text in one.built[0].heard))
    controller = one.built[0]
    assert "halfway there" in controller.heard[0] and one.built[1]._subagent_id in controller.heard[0]
    assert len(one.turns) == 2  # it joined the turn: nothing started a third
    release.set()
    assert one.result()["summary"] == "mine"


def test_a_final_with_workers_running_parks_and_their_final_wakes_the_same_live_child(one):
    gate = threading.Event()

    def sub(_child, _message):
        gate.wait(10)
        return "sub final"

    def controlling(child, _message):
        _below(one, child, sub)
        return "dispatched, ending my turn"
    sid = one.spawn(controlling)["subagent_ids"][0]
    assert one.result()["summary"] == "dispatched, ending my turn"
    controller = one.built[0]
    assert one.worker(sid)["state"] == "draining" and not controller.closed
    one.script.append("read it, all good")
    gate.set()
    _flush_until(lambda: len(one.turns) == 3)
    assert one.turns[-1].child is controller and len(one.built) == 2
    assert "sub final" in one.turns[-1].message and "not from your controller" in one.turns[-1].message
    assert one.result()["summary"] == "read it, all good"
    assert _state(one, sid, "idle") == "idle" and controller.closed


def test_a_session_reviews_for_the_conversation_at_the_top_of_its_workers(one):
    """A worker's own worker asks the human conversation: nothing below it is a coordinator."""
    one.spawn(lambda child, _text: _below(one, child, "leaf done") and "controller done")
    assert one.result()["summary"] == "controller done"
    controller, leaf = one.built
    assert workers.root_session(leaf.session_id) == one.parent.session_id
    assert workers.root_session(controller.session_id) == one.parent.session_id
    assert workers.root_session(one.parent.session_id) == one.parent.session_id


def test_a_worker_stays_open_while_its_own_worker_drains(one):
    def controlling(child, _message):
        _below(one, child, _with_work("sub-task"))
        return "dispatched"
    sid = one.spawn(controlling)["subagent_ids"][0]
    one.result()
    one.script.append("read it")
    _flush_until(lambda: len(one.turns) == 3)
    one.result()
    assert _state(one, sid, "draining") == "draining" and not one.built[0].closed
    one.built[1].work_ends()
    assert _state(one, sid, "idle") == "idle" and one.built[0].closed


def test_stop_on_a_draining_controller_stops_the_workers_it_controls(one):
    gate = threading.Event()

    def sub(child, _message):
        while not child._interrupt_requested and not gate.wait(0.01):
            pass
        return {"final_response": "cut short", "interrupted": True, "completed": False, "api_calls": 1, "messages": []}

    def controlling(child, _message):
        _below(one, child, sub)
        return "dispatched"
    sid = one.spawn(controlling)["subagent_ids"][0]
    one.result()
    _until(lambda: len(one.turns) == 2)
    one.act("stop", sid)
    assert one.built[1]._interrupt_requested
    gate.set()


def test_mail_for_a_controller_with_no_process_goes_up_to_whoever_controls_it(one):
    sid = one.spawn("first")["subagent_ids"][0]
    one.result()
    late = {"type": "worker_message", "event_id": "e-1", "worker": "sa-9", "text": "[WORKER sa-9]\nlate word",
            "session_key": "agent:main:x", "parent_session_id": "worker-session", "controller_worker": sid}
    process_registry.completion_queue.put(late)
    flush_worker_events(process_registry.completion_queue)
    event = one.events(block=False)[0]
    assert event.get("controller_worker") is None
    text = format_process_notification(event)
    assert "late word" in text and sid in text and "action='message'" in text


def test_a_tick_leaves_what_a_root_controller_is_owed_to_its_surface(one):
    one.spawn(lambda child, _m: child.interim_assistant_callback("hello") and "done")
    _until(lambda: process_registry.completion_queue.qsize() >= 2)
    flush_worker_events(process_registry.completion_queue)
    assert {e["type"] for e in one.events(block=False)} == {"worker_message", "async_delegation"}


def test_text_a_turn_never_read_wakes_the_worker_again(one):
    unread = {"final_response": "done", "completed": True, "api_calls": 1, "messages": [],
              "pending_external": "[WORKER sa-9]\nsub final"}
    sid = one.spawn(unread, "read it")["subagent_ids"][0]
    _flush_until(lambda: len(one.turns) == 2)
    assert one.turns[-1].child is one.built[0] and "sub final" in one.turns[-1].message
    assert one.finals(2) == ["done", "read it"] and _state(one, sid, "idle") == "idle"


# -- routes --------------------------------------------------------------------------------------------------------

class Provider:
    name = "fake_routes"
    options = {"haiku": {"model": "claude-haiku-5-5", "provider": "anthropic"}}

    def is_available(self):
        return True

    def task_parameters(self, config):
        return {"option": {"type": "string", "enum": list(self.options), "description": "Which route."}}

    def description(self, config):
        return ""

    def route_task(self, task, config):
        return dict(self.options[task["option"]]) if task.get("option") else {}


@pytest.fixture
def routes(one):
    provider = Provider()
    provider.options = dict(Provider.options)
    with patch("tools.delegate_tool_routes._active_provider", return_value=provider), \
            patch("agent.delegation_registry.configured_backend", return_value=provider.name), \
            patch("agent.delegation_backends.pinned_backend", return_value=""):
        yield provider


def test_the_schema_never_freezes_the_route_menu(routes):
    from tools.delegate_tool import _build_dynamic_schema_overrides
    option = _build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]["option"]
    assert "enum" not in option and "routes" in option["description"]


def test_a_route_configured_after_the_session_started_works(routes, one):
    routes.options["fable"] = {"model": "claude-fable-5-1", "provider": "anthropic"}
    listed = one.act("routes")
    assert [r["name"] for r in listed["routes"]] == ["haiku", "fable"] and listed["note"] == "Which route."
    one.spawn("done", option="fable")
    assert one.result()["model"] == "claude-fable-5-1"


def test_an_unknown_route_names_the_live_ones(routes, one):
    refused = one.spawn(option="opus")
    assert "haiku" in json.dumps(refused)
    assert not one.built


def test_a_worker_keeps_its_route_across_turns(routes, one):
    sid = one.spawn("first", option="haiku")["subagent_ids"][0]
    one.result()
    one.message(sid, "more", "second")
    one.result()
    assert one.turns[-1].child.model == "claude-haiku-5-5"


def test_the_durable_table_exists_on_a_fresh_database(tmp_path):
    import sqlite3
    from persistence_assembly import open_persistence, profile_scope
    db = open_persistence(profile_scope(home=tmp_path))
    db.ready()
    with patch.dict("os.environ", {"HERMES_HOME": str(tmp_path)}):
        workers.get_worker("none")
    tables = {r[0] for r in sqlite3.connect(tmp_path / "state.db").execute("select name from sqlite_master where type='table'")}
    db.close()
    assert "delegation_workers" in tables
