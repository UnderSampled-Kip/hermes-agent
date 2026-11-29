"""An idle cached agent continues its native conversation on a force-reloaded runtime generation, through the real
PluginManager, a real AIAgent and a real SessionDB. The fixture runtime is a generation-tagged plugin whose "native
session" is an in-process fake bound to the session row (``probe_native_id``), like Codex's thread id and Claude's
session id; ``events.log`` records every open/run/close/teardown with the generation that did it."""
from __future__ import annotations

import threading
from pathlib import Path

import hermes_yaml as yaml
import pytest

MODE = "runtime_probe_mode"
SID = "sess-reload-handoff"


def _write_plugin(home: Path, stamp: str, *, name: str = "runtime_probe", mode: str = MODE,
                  broken: bool = False) -> None:
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({"name": "runtime-probe", "version": "0.1.0"}))
    (root / "__init__.py").write_text(
        "import threading\n"
        "from agent.native_runtime_host import NativeHost, NativeRuntime\n"
        "from agent.agent_runtime import Fate\n"
        "from agent.runtime_turn_result import turn_result\n"
        f"STAMP = {stamp!r}\n"
        f"LOG = {str(home / 'events.log')!r}\n"
        "def log(line): open(LOG, 'a').write(line + '\\n')\n"
        "class Session:\n"
        "    def __init__(self, native_id, host):\n"
        "        # ``host`` is the view this session's callbacks use (a reader thread holds the same one)\n"
        "        self.generation, self.native_id, self.host, self.closed = STAMP, native_id, host, False\n"
        "    is_closed = property(lambda self: self.closed)\n"
        "    def pending_work(self): return ()\n"
        "    def request_interrupt(self): pass\n"
        "    def send(self, text, *, external=False):\n"
        "        log('admit %s %s' % (STAMP, self.native_id))\n"
        "        return Fate.DELIVERED\n"
        "    def close(self):\n"
        "        assert self.generation == STAMP, (self.generation, STAMP)\n"
        "        gate = Probe.control.get('close_gate')\n"
        "        if gate is not None:\n"
        "            Probe.control['closing'].set(); assert gate.wait(20)\n"
        "        if Probe.control.get('close_error'):  # fails before its native resource is released\n"
        "            raise RuntimeError(Probe.control['close_error'])\n"
        "        self.closed = True\n"
        "        log('close %s %s' % (STAMP, self.native_id))\n"
        "class Probe(NativeRuntime):\n"
        f"    name = {name!r}\n    api_mode = {mode!r}\n    session_attr = '_probe_session'\n"
        "    retain_idle_session = True  # like Claude: the idle session is kept between turns\n"
        "    control = {}\n"
        "    def eligible(self, provider, requested_provider=''): return True\n"
        "    def run_native_turn(self, host, *, messages, **turn):\n"
        "        session = host.session\n"
        "        if session is None:\n"
        "            bound = host.binding_get('probe_native_id')\n"
        "            session = host.session = Session(bound or 'native-' + STAMP, host)\n"
        "            log('open %s %s resumed=%s' % (STAMP, session.native_id, bool(bound)))\n"
        "        assert session.generation == STAMP and not session.closed, (session.generation, STAMP)\n"
        "        log('run %s %s' % (STAMP, session.native_id))\n"
        "        # host services captured at session open, as Codex/Claude hand them to readers and workers\n"
        "        Probe.control.setdefault('captured', []).append(\n"
        "            (host.publish_background, host.background_lease_factory, host.approval_callback()))\n"
        "        text = 'ran %s on %s' % (STAMP, session.native_id)\n"
        "        messages.append({'role': 'assistant', 'content': text})\n"
        "        host.binding_patch({'probe_native_id': session.native_id})\n"
        "        return turn_result((False, None), messages, api_calls=1, completed=True, error=None,\n"
        "                           final_response=text)\n"
        "def register(ctx):\n"
        + ("    raise RuntimeError('broken release')\n" if broken else "")
        + "    ctx.register_runtime_provider(Probe())\n"
        "    ctx.on_unload(lambda: log('teardown ' + STAMP))\n"
    )
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n")


def _events(home: Path) -> list[str]:
    log = home / "events.log"
    return log.read_text().splitlines() if log.exists() else []


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager
    from hermes_state import SessionDB

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    _write_plugin(home, "v1")
    discover_plugins()
    manager = get_plugin_manager()
    db = SessionDB(tmp_path / "state.db")
    agents = []

    def make_agent():
        from run_agent import AIAgent
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=MODE, model="m1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
                        session_db=db, session_id=SID)
        agent._spawn_background_review = lambda **kw: None
        agents.append(agent)
        return agent

    try:
        yield home, manager, db, make_agent
    finally:
        for agent in agents:
            agent.close()
        manager.unload()
        _reset_plugin_managers_for_tests()
        db.close()


def _turn(agent, text, history):
    result = agent.run_conversation(text, conversation_history=history)
    return result["final_response"], result["messages"]


def _first_turn(home, manager, make_agent):
    from agent.agent_runtime import Release, get_runtime, release_after_turn
    v1 = get_runtime("runtime_probe")
    agent = make_agent()
    final, history = _turn(agent, "remember amber", [])
    assert final == "ran v1 on native-v1"
    assert release_after_turn(agent) == {"runtime_probe": Release.RETAINED}  # the gateway's between-turns release
    return v1, agent, agent._probe_session, history


def _user_rows(db) -> list[str]:
    return [row["content"] for row in db.get_messages(SID) if row["role"] == "user"]


def test_idle_cached_agent_continues_the_same_native_conversation_on_the_reloaded_generation(handoff):
    from agent.agent_runtime import Fate, SessionRef, get_runtime, send
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    _write_plugin(home, "v2-reloaded")  # different length: same-size source in one second reuses the stale .pyc
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    assert v2 is not v1 and not manager.unload_refusals and type(v2) is not type(v1)

    final, _ = _turn(agent, "which word?", history)
    # the same cached agent ran on v2, which resumed the SAME durable native conversation; v1 never ran again and
    # its session was closed by v1 itself (after its plugin's on_unload, before v2 opened)
    assert final == "ran v2-reloaded on native-v1"
    assert _events(home) == ["open v1 native-v1 resumed=False", "run v1 native-v1", "teardown v1",
                             "close v1 native-v1", "open v2-reloaded native-v1 resumed=True",
                             "run v2-reloaded native-v1"]
    assert old.closed and agent._probe_session is not old and agent._agent_runtime_ref is v2
    assert db.get_session_model_config_value(SID, "probe_native_id") == "native-v1"
    assert _user_rows(db) == ["remember amber", "which word?"]  # no row added by the handoff

    # a late callback of the closed v1 session cannot reach the conversation v2 now serves
    for late in (lambda host: host.binding_patch({"probe_native_id": "stale"}),
                 lambda host: setattr(host, "session", None), lambda host: host.touch("late")):
        with pytest.raises(RuntimeSelectionError, match="no longer serves"):
            late(old.host)
    assert agent._probe_session.generation == "v2-reloaded" and not agent._probe_session.closed
    assert db.get_session_model_config_value(SID, "probe_native_id") == "native-v1"
    # host async events now enter the live v2 session, never the retired one
    assert send(SessionRef(agent), "done", external=True) is Fate.DELIVERED
    assert _events(home)[-1] == "admit v2-reloaded native-v1"


def test_failed_replacement_fails_closed_and_keeps_the_session_and_binding(handoff):
    from agent.agent_runtime import get_runtime
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    _write_plugin(home, "v2-broken", broken=True)
    manager.discover_and_load(force=True)
    assert get_runtime("runtime_probe") is None and _events(home)[-1] == "teardown v1"

    with pytest.raises(RuntimeSelectionError, match="unloaded or replaced"):
        agent.run_conversation("which word?", conversation_history=history)
    # nothing was closed or rebound, and no new native conversation was started anywhere
    assert not old.closed and agent._probe_session is old and agent._agent_runtime_ref is v1
    assert db.get_session_model_config_value(SID, "probe_native_id") == "native-v1"
    assert not any(line.startswith(("open v2", "run v2", "close")) for line in _events(home))

    _write_plugin(home, "v3-fixed")  # the next good release adopts the same conversation
    manager.discover_and_load(force=True)
    final, _ = _turn(agent, "and now?", history)
    assert final == "ran v3-fixed on native-v1" and old.closed
    assert _events(home)[-3:] == ["close v1 native-v1", "open v3-fixed native-v1 resumed=True", "run v3-fixed native-v1"]


@pytest.mark.parametrize("replacement", [dict(name="other_probe"), dict(mode="other_probe_mode")])
def test_a_different_runtime_cannot_take_over_the_session(handoff, replacement):
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    _write_plugin(home, "v2-other", **replacement)
    manager.discover_and_load(force=True)
    with pytest.raises(RuntimeSelectionError):
        agent.run_conversation("which word?", conversation_history=history)
    assert not old.closed and agent._probe_session is old and agent._agent_runtime_ref is v1
    assert not any(line.startswith(("open v2", "run v2", "close")) for line in _events(home))


def test_another_profiles_same_named_runtime_cannot_adopt_the_session(handoff, tmp_path, monkeypatch):
    """Profile authority: even with another profile's home active, its own ``runtime_probe`` (same name, same api_mode)
    is not a replacement for this profile's retired generation."""
    from agent.agent_runtime import get_runtime, turn_runtime
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    other = tmp_path / "other-profile"
    other.mkdir()
    _write_plugin(other, "other-v1")
    monkeypatch.setenv("HERMES_HOME", str(other))
    discover_plugins()
    other_manager = get_plugin_manager()
    try:
        foreign = get_runtime("runtime_probe")
        assert foreign is not None and foreign is not v1
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert manager.unload("runtime-probe") is True and get_runtime("runtime_probe") is None
        monkeypatch.setenv("HERMES_HOME", str(other))  # a leaked scope: the other profile's registration is visible
        assert turn_runtime(agent) is v1  # still the retired owner, so admission fails closed
        assert not old.closed and agent._probe_session is old and agent._agent_runtime_ref is v1
        assert not any(line.startswith("close") for line in _events(home) + _events(other))
    finally:
        other_manager.unload()
        monkeypatch.setenv("HERMES_HOME", str(home))


def test_no_turn_is_admitted_while_the_replaced_session_closes_and_the_lock_stays_free(handoff):
    from agent.agent_runtime import begin_runtime_turn, end_runtime_turn, get_runtime

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    _write_plugin(home, "v2-reloaded")
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    closing, gate = threading.Event(), threading.Event()
    v1.control.update(close_gate=gate, closing=closing)  # v1's close blocks: the teardown in progress
    results: list = []
    worker = threading.Thread(target=lambda: results.append(_turn(agent, "which word?", history)[0]), daemon=True)
    worker.start()
    try:
        assert closing.wait(20)
        # this agent cannot start work on v2 mid-teardown; other agents are admitted at once (no lock held)
        assert begin_runtime_turn(agent, v2) is False
        bystander = make_agent()
        assert begin_runtime_turn(bystander, v2) is True
        end_runtime_turn(bystander)
    finally:
        gate.set()
        worker.join(20)
    assert results == ["ran v2-reloaded on native-v1"]
    assert [line for line in _events(home) if line.startswith(("run", "close"))] == [
        "run v1 native-v1", "close v1 native-v1", "run v2-reloaded native-v1"]


def test_failed_close_of_the_replaced_session_fails_closed_and_a_later_turn_retries(handoff):
    """The replaced generation's ``close()`` raises before releasing its native resource: no successor may open the same
    durable binding while it may still be live. The owner, session and binding are kept, the turn is refused with the
    cause, and a later turn retries the close and then continues on the replacement."""
    from agent.agent_runtime import get_runtime
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home, manager, db, make_agent = handoff
    v1, agent, old, history = _first_turn(home, manager, make_agent)
    _write_plugin(home, "v2-reloaded")
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    v1.control["close_error"] = "app-server still draining"

    with pytest.raises(RuntimeSelectionError, match="could not be closed") as refused:
        agent.run_conversation("which word?", conversation_history=history)
    assert isinstance(refused.value.__cause__, RuntimeError) and "still draining" in str(refused.value)
    assert not old.closed and agent._probe_session is old and agent._agent_runtime_ref is v1
    assert db.get_session_model_config_value(SID, "probe_native_id") == "native-v1"
    assert not any(line.startswith(("open v2", "run v2", "close")) for line in _events(home))

    v1.control.pop("close_error")  # the later deliberate retry: the next turn closes it and hands off
    final, _ = _turn(agent, "which word?", history)
    assert final == "ran v2-reloaded on native-v1" and old.closed and agent._agent_runtime_ref is v2
    assert _events(home)[-3:] == ["close v1 native-v1", "open v2-reloaded native-v1 resumed=True",
                                  "run v2-reloaded native-v1"]


def test_services_captured_before_the_reload_do_not_reach_the_conversation_after_handoff(handoff, monkeypatch):
    """``publish_background``, the lease factory and the approval callback a v1 session captured at open are bound to
    v1: once the conversation moved to v2 they deliver nothing (None / no lease / unavailable), while v2's own do."""
    import agent.transports.native_approval as native_approval
    from agent.agent_runtime import get_runtime
    from hermes_cli.runtime_provider import RuntimeSelectionError

    home, manager, db, make_agent = handoff
    calls: list = []
    monkeypatch.setattr(native_approval, "resolve_approval_callback",
                        lambda: lambda command, description, **kw: calls.append(("ask", command)) or "once")
    agent = make_agent()
    agent._native_background_publish = lambda payload: calls.append(("publish", payload["id"])) or True
    agent._native_background_lease_factory = lambda: calls.append(("lease",)) or "lease"
    v1 = get_runtime("runtime_probe")
    _, history = _turn(agent, "remember amber", [])
    publish, lease_factory, ask = v1.control["captured"][-1]
    assert (publish({"id": "before"}), lease_factory(), ask("ls", "pre")) == (True, "lease", "once")
    calls.clear()

    _write_plugin(home, "v2-reloaded")
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    assert _turn(agent, "which word?", history)[0] == "ran v2-reloaded on native-v1"
    assert publish({"id": "late"}) is None and ask("rm -rf /", "late") == "unavailable"
    with pytest.raises(RuntimeSelectionError, match="no longer serves"):
        lease_factory()
    assert calls == []  # nothing captured by v1 reached the conversation v2 now serves
    publish2, lease_factory2, ask2 = v2.control["captured"][-1]
    assert (publish2({"id": "v2"}), lease_factory2(), ask2("ls", "v2")) == (True, "lease", "once")
    assert calls == [("publish", "v2"), ("lease",), ("ask", "ls")]
