"""Plugin unload/force-reload while a runtime owns active native work, through the real PluginManager and a real AIAgent
dispatch. The fixture runtime is a generation-tagged plugin; its "native session" is an in-process fake (no Codex/Claude
process or provider), ``teardown.log`` is the plugin's ``on_unload`` resource cleanup, and every entry into the runtime
(turn, compaction, send) logs whether that plugin-owned resource was still open."""
from __future__ import annotations

import threading
from pathlib import Path

import hermes_yaml as yaml
import pytest

from agent.agent_runtime import (
    Release,
    Fate,
    SessionRef,
    send,
    begin_runtime_turn,
    close_runtime_sessions,
    get_runtime,
    get_runtime_for_agent,
    pending_runtime_work,
    release_after_turn,
)
from hermes_cli.plugins_ledger import PluginRegistration
from hermes_cli.runtime_provider import RuntimeSelectionError

MODE = "runtime_probe_mode"


def _write_plugin(home: Path, stamp: str) -> None:
    root = home / "plugins" / "runtime-probe"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "runtime-probe", "version": "0.1.0", "description": "unload guard fixture",
    }))
    (root / "__init__.py").write_text(
        "import threading\n"
        "from types import SimpleNamespace\n"
        "from agent.native_runtime_host import NativeHost, NativeRuntime\n"
        "from agent.agent_runtime import Fate\n"
        "from agent.runtime_turn_result import turn_result\n"
        f"STAMP = {stamp!r}\n"
        f"LOG = {str(home / 'teardown.log')!r}\n"
        f"TURNS = {str(home / 'turns.log')!r}\n"
        "RESOURCE = {'open': True}  # plugin-owned resource that on_unload really closes\n"
        "class Session:\n"
        "    def __init__(self): self.generation, self.jobs, self.closed, self.interrupts = STAMP, set(), False, []\n"
        "    is_closed = property(lambda self: self.closed)\n"
        "    def pending_work(self): return tuple(sorted(self.jobs))\n"
        "    def request_interrupt(self): self.interrupts.append(STAMP)\n"
        "    def send(self, text, *, external=False):\n"
        "        entered('send')\n"
        "        return Fate.DELIVERED\n"
        "    def close(self):\n"
        "        assert self.generation == STAMP, (self.generation, STAMP)\n"
        "        self.closed = True; self.jobs.clear()\n"
        "        open(LOG, 'a').write('close-session ' + STAMP + '\\n')\n"
        "def entered(what):\n"
        "    open(TURNS, 'a').write('%s %s resource_open=%s\\n' % (what, STAMP, RESOURCE['open']))\n"
        "def hold(controls):\n"
        "    gate = controls.get('gate')\n"
        "    if gate is not None:\n"
        "        controls['started'].set(); assert gate.wait(20)\n"
        "class Probe(NativeRuntime):\n"
        f"    name = 'runtime_probe'\n    api_mode = {MODE!r}\n    session_attr = '_probe_session'\n"
        "    post_final_work = 'runtime'\n"
        "    control = {}  # test controls per Hermes session id (job, gate); read through the view, not the agent\n"
        "    def eligible(self, provider, requested_provider=''): return True\n"
        "    def run_native_turn(self, host, *, messages, **turn):\n"
        "        assert type(host) is NativeHost\n"
        "        entered('run_turn')\n"
        "        session = host.session\n"
        "        if session is None: session = host.session = Session()\n"
        "        assert session.generation == STAMP and not session.closed, (session.generation, STAMP)\n"
        "        controls = self.control.get(host.session_id, {})\n"
        "        hold(controls)\n"
        "        if controls.get('job'): session.jobs.add(controls['job'])\n"
        "        messages.append({'role': 'assistant', 'content': 'ran ' + STAMP})\n"
        "        return turn_result((False, None), messages, api_calls=1, completed=True, error=None,\n"
        "                           final_response='ran ' + STAMP, agent_persisted=True)\n"
        "    def compact_native(self, host, messages, task_id):\n"
        "        assert type(host) is NativeHost\n"
        "        def operation():\n"
        "            entered('compact')\n"
        "            hold(self.control.get(host.session_id, {}))\n"
        "            return SimpleNamespace(error=None, interrupted=False, compacted=True, no_op_reason=None)\n"
        "        return operation\n"
        "def register(ctx):\n"
        "    ctx.register_runtime_provider(Probe())\n"
        "    def teardown():\n"
        "        RESOURCE['open'] = False\n"
        "        open(LOG, 'a').write('teardown ' + STAMP + '\\n')\n"
        "    ctx.on_unload(teardown)\n"
    )
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n")


def _teardown(home: Path) -> list[str]:
    log = home / "teardown.log"
    return log.read_text().splitlines() if log.exists() else []


def _turns(home: Path) -> list[str]:
    log = home / "turns.log"
    return log.read_text().splitlines() if log.exists() else []


def _control(agent, **values):
    """Set the fixture plugin's per-conversation controls (``job``, ``gate`` + ``started``) on the generation this agent
    dispatches to; the plugin reads them through ``host.session_id``."""
    get_runtime_for_agent(agent).control.setdefault(agent.session_id, {}).update(values)


def _bound(make_agent, **controls):
    """An agent that ran one turn on v1, so it owns that generation (and, with ``job``, its pending native work)."""
    agent = make_agent()
    _control(agent, **controls)
    assert agent.run_conversation("one")["final_response"] == "ran v1"
    return agent


def _add_on_unload(manager, release):
    """A further plugin cleanup, run after the fixture's own ``on_unload``."""
    registration = PluginRegistration(kind="on_unload", key="blocker", plugin_key="runtime-probe", release=release)
    manager._ownership_ledger["runtime-probe"].append(registration)
    manager._registration_order.append(registration)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    from hermes_cli.plugins import _reset_plugin_managers_for_tests, discover_plugins, get_plugin_manager

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _reset_plugin_managers_for_tests()
    _write_plugin(home, "v1")
    discover_plugins()
    manager = get_plugin_manager()  # the manager a real AIAgent's discovery uses for this home
    v1 = get_runtime("runtime_probe")
    assert v1 is not None
    agents = []

    def make_agent():
        from run_agent import AIAgent
        agent = AIAgent(api_key="stub", base_url="https://stub.invalid", provider="openai", api_mode=MODE, model="m1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[])
        agent._spawn_background_review = lambda **kw: None
        agent.api_mode = MODE
        agents.append(agent)
        return agent

    try:
        yield home, manager, v1, make_agent
    finally:
        for agent in agents:
            agent.close()
        manager.unload()
        _reset_plugin_managers_for_tests()


def test_unload_and_force_reload_refuse_while_owned_native_work_is_pending(probe):
    home, manager, v1, make_agent = probe
    busy = _bound(make_agent, job="job-1")
    session = busy._probe_session
    assert pending_runtime_work(busy) == ("job-1",)

    # explicit unload: refused before any disposal; the plugin, registration and on_unload resources stay intact
    assert manager.unload("runtime-probe") is False
    assert get_runtime("runtime_probe") is v1 and "runtime-probe" in manager._plugins
    assert _teardown(home) == [] and not session.closed and session.pending_work() == ("job-1",)
    assert "job-1" in manager.unload_refusals["runtime-probe"][0]
    # force rediscovery with changed code is refused as a whole: v1 stays live, v2 is not installed or half-loaded
    _write_plugin(home, "v2-reloaded")
    manager.discover_and_load(force=True)
    assert get_runtime("runtime_probe") is v1 and _teardown(home) == []
    assert "runtime-probe" in manager._plugins and manager.unload_refusals
    # existing and new agents stay coherent on the original generation
    assert get_runtime_for_agent(make_agent()) is v1
    assert busy.run_conversation("again")["final_response"] == "ran v1"
    assert busy._probe_session is session and not session.closed

    # native work reaches its terminal event: reload now replaces the registration for new agents
    session.jobs.clear()
    manager.discover_and_load(force=True)
    v2 = get_runtime("runtime_probe")
    assert v2 is not v1 and _teardown(home) == ["teardown v1"] and not manager.unload_refusals
    # the idle old session still exists and is released through its original owner
    assert get_runtime_for_agent(busy) is v1 and busy._probe_session is session
    assert release_after_turn(busy) == {"runtime_probe": Release.RELEASED}
    assert _teardown(home) == ["teardown v1", "close-session v1"]
    fresh = make_agent()
    assert fresh.run_conversation("new")["final_response"] == "ran v2-reloaded"


def test_foreground_turn_in_flight_blocks_unload_until_it_settles(probe):
    home, manager, v1, make_agent = probe
    agent = make_agent()
    gate, started = threading.Event(), threading.Event()
    _control(agent, gate=gate, started=started)
    results: list = []
    worker = threading.Thread(target=lambda: results.append(agent.run_conversation("long")), daemon=True)
    worker.start()
    try:
        assert started.wait(20)
        assert manager.unload() is False
        assert get_runtime("runtime_probe") is v1 and _teardown(home) == []
        assert any(item.startswith("foreground_turn") for item in manager.unload_refusals["runtime-probe"])
    finally:
        gate.set()
        worker.join(20)
    assert results and results[0]["final_response"] == "ran v1"
    assert manager.unload() is True and get_runtime("runtime_probe") is None and _teardown(home) == ["teardown v1"]


def test_gateway_reload_plugins_verb_reports_refusal_instead_of_reloaded(probe):
    from gateway.run_plugin_rewire import reload_plugins_verb

    home, manager, v1, make_agent = probe
    _bound(make_agent, job="job-1")
    _write_plugin(home, "v2-reloaded")
    answer = reload_plugins_verb(object(), None)({})
    assert answer["reloaded"] is False and "job-1" in answer["refused"]["runtime-probe"]
    assert get_runtime("runtime_probe") is v1 and _teardown(home) == []


def test_pending_work_that_cannot_be_read_counts_as_active(probe, monkeypatch):
    home, manager, v1, make_agent = probe
    _bound(make_agent)
    monkeypatch.setattr(v1, "pending_work", lambda _agent: (_ for _ in ()).throw(RuntimeError("protocol error")))
    assert manager.unload() is False and manager.unload_refusals["runtime-probe"] == ("pending_work_unavailable",)
    assert get_runtime("runtime_probe") is v1 and _teardown(home) == []


def test_idle_session_does_not_block_unload_and_its_owner_is_never_readmitted(probe):
    home, manager, v1, make_agent = probe
    agent = _bound(make_agent)
    session = agent._probe_session
    assert session.pending_work() == ()
    assert manager.unload("runtime-probe") is True and not manager.unload_refusals
    assert get_runtime("runtime_probe") is None and _teardown(home) == ["teardown v1"]

    # the retired generation must never execute again on its torn-down resources; failing closed is the supported result
    with pytest.raises(RuntimeSelectionError, match="'runtime_probe' was unloaded or replaced .* retired"):
        agent.run_conversation("two")
    assert _turns(home) == ["run_turn v1 resource_open=True"], _turns(home)
    # cleanup still goes through the creating generation, and is not blocked by the admission refusal
    assert get_runtime_for_agent(agent) is v1 and not session.closed
    close_runtime_sessions(agent)
    assert session.closed and _teardown(home) == ["teardown v1", "close-session v1"]


def test_unload_check_and_retire_are_atomic_with_admission(probe, monkeypatch):
    """Admission waits while the guard decides (it holds the admission lock across the check and the retire), so a
    turn cannot slip in between an empty-work verdict and the retirement it authorises."""
    home, manager, v1, make_agent = probe
    _bound(make_agent)  # its pending_work is what the guard consults
    fresh = make_agent()
    checking, proceed = threading.Event(), threading.Event()

    def slow_pending_work(agent):  # a probe only: real pending_work must observe and return
        checking.set()
        assert proceed.wait(20)
        return ()

    monkeypatch.setattr(v1, "pending_work", slow_pending_work)
    outcome: list = []
    unloader = threading.Thread(target=lambda: outcome.append(("unload", manager.unload("runtime-probe"))), daemon=True)
    unloader.start()
    assert checking.wait(20)
    admit = threading.Thread(target=lambda: outcome.append(("begin", begin_runtime_turn(fresh, v1))), daemon=True)
    admit.start()
    admit.join(0.3)
    assert admit.is_alive(), "admission must wait while the unload check holds the runtime"
    proceed.set()
    unloader.join(20)
    admit.join(20)
    assert ("unload", True) in outcome and ("begin", False) in outcome, outcome
    assert get_runtime("runtime_probe") is None and _turns(home) == ["run_turn v1 resource_open=True"]


def test_on_unload_may_wait_for_a_thread_that_starts_runtime_work(probe):
    """Unload retires the runtime under the admission lock, then runs ``on_unload`` callbacks outside it, so there is
    no wait-for edge between plugin teardown and admission: the earlier design held the lock and this join timed out."""
    home, manager, v1, make_agent = probe
    fresh = make_agent()
    seen: list = []

    def joining_cleanup():
        worker = threading.Thread(target=lambda: seen.append(begin_runtime_turn(fresh, v1)), daemon=True)
        worker.start()
        worker.join(5)
        seen.append(("worker_alive", worker.is_alive()))

    _add_on_unload(manager, joining_cleanup)
    assert manager.unload("runtime-probe") is True
    assert seen == [False, ("worker_alive", False)], seen  # refused at once, not blocked behind the callback
    assert not hasattr(fresh, "_agent_runtime_ref")


def test_send_enters_only_the_live_owner_and_never_a_retired_generation(probe):
    home, manager, v1, make_agent = probe
    old = _bound(make_agent)
    assert send(SessionRef(old), "hi", external=True) is Fate.DELIVERED
    _write_plugin(home, "v2-reloaded")
    manager.discover_and_load(force=True)  # idle: reload proceeds and v1's on_unload closes its resource

    assert send(SessionRef(old), "hi", external=True) is Fate.MISSED
    assert _turns(home) == ["run_turn v1 resource_open=True", "send v1 resource_open=True"]


def test_interrupt_after_unload_still_reaches_the_owner_session(probe):
    home, manager, v1, make_agent = probe
    agent = _bound(make_agent)
    session = agent._probe_session
    assert manager.unload("runtime-probe") is True
    agent.interrupt("stop")
    assert session.interrupts == ["v1"]


def test_native_compaction_in_flight_blocks_unload_and_retired_generation_never_compacts(probe):
    from agent.conversation_compression_checkpoint import CompressionCheckpointUnavailable

    home, manager, v1, make_agent = probe
    agent = _bound(make_agent)
    agent.compression_checkpoint_required = False
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    gate, started = threading.Event(), threading.Event()
    _control(agent, gate=gate, started=started)
    results: list = []
    worker = threading.Thread(target=lambda: results.append(agent._compress_context(list(history), "sys", force=True)),
                              daemon=True)
    worker.start()
    try:
        assert started.wait(20)
        assert manager.unload("runtime-probe") is False
        assert any(item.startswith("native_compaction:") for item in manager.unload_refusals["runtime-probe"])
        assert _teardown(home) == []
    finally:
        gate.set()
        worker.join(20)
    assert results and results[0][0] == history  # the runtime compacted its own session; Hermes' mirror is kept
    v1.control.pop(agent.session_id)
    assert manager.unload("runtime-probe") is True and _teardown(home) == ["teardown v1"]
    with pytest.raises(CompressionCheckpointUnavailable, match="unloaded or replaced"):
        agent._compress_context(list(history), "sys", force=True)
    assert _turns(home) == ["run_turn v1 resource_open=True", "compact v1 resource_open=True"]


def test_selected_runtime_removed_before_first_turn_fails_closed(probe, monkeypatch):
    home, manager, v1, make_agent = probe
    called = []
    monkeypatch.setattr("agent.hermes_runtime.run_turn", lambda *a, **kw: called.append("hermes"))
    agent = make_agent()  # selected while registered; never dispatched, so it owns nothing
    assert manager.unload("runtime-probe") is True
    with pytest.raises(RuntimeSelectionError, match="does not identify a registered runtime"):
        agent.run_conversation("one")
    assert called == [] and _turns(home) == []


def test_busy_runtime_does_not_block_targeted_unload_of_another_plugin(probe):
    home, manager, v1, make_agent = probe
    other = home / "plugins" / "other-probe"
    other.mkdir(parents=True)
    (other / "plugin.yaml").write_text(yaml.safe_dump({"name": "other-probe", "version": "0.1.0"}))
    (other / "__init__.py").write_text(
        f"def register(ctx):\n    ctx.on_unload(lambda: open({str(home / 'teardown.log')!r}, 'a').write('teardown other\\n'))\n")
    _write_plugin(home, "v1-again")  # nothing is bound yet, so this force reload is not refused
    (home / "config.yaml").write_text("plugins:\n  enabled:\n    - runtime-probe\n    - other-probe\n")
    manager.discover_and_load(force=True)
    assert manager._plugins["other-probe"].enabled and _teardown(home) == ["teardown v1"]
    busy = make_agent()
    _control(busy, job="job-1")
    busy.run_conversation("start")
    assert manager.unload("other-probe") is True and _teardown(home) == ["teardown v1", "teardown other"]
    assert manager.unload("runtime-probe") is False and "other-probe" not in manager.unload_refusals
