"""How a native runtime's dynamic tool catalog follows what the runtime can do with Hermes tools.

A runtime that defers tool schemas itself lists every Hermes tool as its own wire tool (``direct``). Ordinary Hermes Tool
Search puts plugin/MCP tools behind ``tool_search``/``tool_describe``/``tool_call``, so a native
runtime saw only ``hermes_tool_call`` for them and its own permission rules could not name the real tool. With
``NativeRuntime.direct_tools`` the catalog lists them under their own names and real schemas, and a call runs the
same scope check, hooks and dispatch the ``tool_call`` unwrap gives it.

A runtime whose tool list is frozen at session start (Codex's ``dynamicTools``, accepted on ``thread/start`` only) lists
the tools known then natively (``fixed_tools``) and keeps ``tool_search``/``tool_describe``/``tool_call`` for what arrives
later. Hermes' curated cold tools go into a ``deferLoading`` namespace: Codex refuses ``deferLoading`` on a top-level
function, and refuses a list that mixes typed and untyped entries (``normalize_dynamic_tool_specs``).

Real: ``AIAgent``, toolsets, Tool Search assembly, ``SessionDB``, the sequential executor, ``model_tools`` dispatch.
Fake: plugin tools registered in the real registry, and the pre_tool_call hook dispatcher (a recorder)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.transports import dynamic_tools


REVIEW_SCHEMA = {"name": "fake_review", "description": "Answer a background child's permission ask.",
                 "parameters": {"type": "object", "properties": {
                     "action": {"type": "string", "enum": ["approve", "deny"]},
                     "request_id": {"type": "string"}}, "required": ["action"]}}
ARGS = {"action": "approve", "request_id": "req-1"}
TRIO = {"hermes_tool_search", "hermes_tool_describe", "hermes_tool_call"}
LATE = "fake_late"


@pytest.fixture
def plugin_tools():
    """Plugin tools in the real registry (toolsets ``fakereview`` and ``fakeother``), removed afterwards."""
    from tools.registry import registry
    ran = []

    def register(name, toolset, schema=None):
        def handler(args, task_id=None, **kw):
            ran.append((name, dict(args)))
            return json.dumps({"ok": True, "tool": name, "args": args})
        registry.register(name=name, toolset=toolset, schema=schema or {
            "name": name, "description": f"{name} tool", "parameters": {"type": "object", "properties": {}}},
            handler=handler)
        added.append(name)
    added: list[str] = []
    register("fake_review", "fakereview", REVIEW_SCHEMA)
    register("fake_other", "fakeother")
    yield SimpleNamespace(ran=ran, register=register)
    for name in added:
        if registry.get_entry(name) is not None:
            registry.deregister(name)


def build_agent(tmp_path, toolsets, config="tools:\n  tool_search:\n    enabled: on\n"):
    from hermes_constants import get_hermes_home
    from hermes_state import SessionDB
    from run_agent import AIAgent
    (get_hermes_home() / "config.yaml").write_text(config, encoding="utf-8")
    db = SessionDB(tmp_path / "state.db")
    agent = AIAgent(api_key="stub", base_url="https://stub.invalid", quiet_mode=True, skip_context_files=True,
                    skip_memory=True, enabled_toolsets=toolsets, session_db=db, session_id="dyn")
    agent._spawn_background_review = lambda **kw: None
    agent._ensure_db_session()
    agent.db = db
    return agent, db


@pytest.fixture
def agent(tmp_path, plugin_tools):
    agent, db = build_agent(tmp_path, ["memory", "todo", "fakereview"])
    yield agent
    agent.close()
    db.close()


@pytest.fixture
def hooks(monkeypatch):
    """Record (and optionally block) the pre_tool_call policy hook the executor runs for every call."""
    from hermes_cli import plugins
    seen, block = [], {}

    def dispatch(tool_name, args, **kw):
        seen.append((tool_name, dict(args or {})))
        return block.get(tool_name), None
    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", dispatch)
    return SimpleNamespace(seen=seen, block=block)


def _run(agent, names, wire, args, call_id, *, direct=True):
    return dynamic_tools.execute(agent, names, [{"role": "user", "content": "go"}], "t", wire, args, call_id,
                                 direct=direct)


def test_the_direct_catalog_lists_every_reachable_tool_with_its_real_schema(agent):
    # The ordinary catalog (any runtime that did not opt in) names the bridge, not the tool.
    ordinary = dynamic_tools.tool_catalog(agent)[1]
    assert "hermes_tool_call" in ordinary and "hermes_fake_review" not in ordinary
    assert "fake_review" not in agent.valid_tool_names
    tools, names, fingerprint = dynamic_tools.tool_catalog(agent, direct=True)
    assert names["hermes_fake_review"] == "fake_review"
    review = next(t for t in tools if t["name"] == "hermes_fake_review")
    assert review["inputSchema"] == REVIEW_SCHEMA["parameters"]
    assert review["description"] == REVIEW_SCHEMA["description"]
    # No connectors in scope: nothing is left that only the bridge can reach, so the trio is gone.
    assert not {"hermes_tool_search", "hermes_tool_describe", "hermes_tool_call"} & set(names)
    # Toolset gating is the session's: a plugin tool of a toolset the session was not granted is not listed.
    assert "hermes_fake_other" not in names
    # The eager tools keep their bytes and order at the head.
    eager = [t for t in dynamic_tools.tool_catalog(agent)[0] if not t["name"].startswith("hermes_tool_")]
    assert tools[:len(eager)] == eager
    assert fingerprint != dynamic_tools.tool_catalog(agent)[2]


def test_a_direct_call_runs_the_same_hooks_and_dispatch_as_tool_call(agent, plugin_tools, hooks):
    _, bridge_names, _ = dynamic_tools.tool_catalog(agent)
    via_bridge = _run(agent, bridge_names, "hermes_tool_call", {"calls": [{"name": "fake_review", "arguments": ARGS}]},
                      "call-bridge", direct=False)
    _, names, _ = dynamic_tools.tool_catalog(agent, direct=True)
    direct = _run(agent, names, "hermes_fake_review", ARGS, "call-direct")
    assert via_bridge.refusal is None and direct.refusal is None
    assert hooks.seen == [("fake_review", ARGS), ("fake_review", ARGS)]
    assert plugin_tools.ran == [("fake_review", ARGS), ("fake_review", ARGS)]
    assert json.loads(direct.content) == json.loads(via_bridge.content)
    # The transcript names the real tool, as for any eager tool.
    assert direct.committed[0]["tool_calls"][0]["function"]["name"] == "fake_review"
    assert [r["role"] for r in direct.committed] == ["assistant", "tool"]
    # A blocking hook blocks the direct call exactly as it blocks the bridged one.
    hooks.block["fake_review"] = "blocked by policy"
    blocked = _run(agent, names, "hermes_fake_review", ARGS, "call-blocked")
    blocked_bridge = _run(agent, bridge_names, "hermes_tool_call",
                          {"calls": [{"name": "fake_review", "arguments": ARGS}]}, "call-blocked-b", direct=False)
    assert len(plugin_tools.ran) == 2
    assert "blocked by policy" in blocked.content and "blocked by policy" in blocked_bridge.content


def test_authorization_is_reread_at_call_time(agent, plugin_tools):
    from agent.transports.dynamic_tools import NOT_ENABLED
    _, names, _ = dynamic_tools.tool_catalog(agent, direct=True)
    # A runtime that did not opt in cannot run a deferred tool by its own name (Codex keeps today's rule).
    assert _run(agent, names, "hermes_fake_review", ARGS, "c1", direct=False).refusal == NOT_ENABLED
    # A toolset refresh that removes the toolset revokes the listed tool, as it revokes it from tool_call.
    agent.enabled_toolsets = ["memory", "todo"]
    assert _run(agent, names, "hermes_fake_review", ARGS, "c2").refusal == NOT_ENABLED
    agent.enabled_toolsets = ["memory", "todo", "fakereview"]
    # A session that lost the bridge itself (no tool_call) reaches no deferred tool.
    live = agent.valid_tool_names
    agent.valid_tool_names = set(live) - {"tool_call"}
    assert _run(agent, names, "hermes_fake_review", ARGS, "c3").refusal == NOT_ENABLED
    agent.valid_tool_names = live
    # A tool the session's platform drops stays dropped.
    agent.platform = "fake"
    from tools import toolsets
    real = toolsets.agent_tool_drops
    toolsets.agent_tool_drops = lambda a: frozenset({"fake_review"})
    try:
        assert "hermes_fake_review" not in dynamic_tools.tool_catalog(agent, direct=True)[1]
        assert _run(agent, names, "hermes_fake_review", ARGS, "c4").refusal == NOT_ENABLED
    finally:
        toolsets.agent_tool_drops = real
    assert plugin_tools.ran == []
    assert _run(agent, names, "hermes_fake_review", ARGS, "c5").refusal is None


def test_a_tool_registered_mid_session_is_listed_on_the_next_catalog(agent, plugin_tools):
    """A plugin or connection that registers tools later is listed by the next catalog build (the runtime compares
    fingerprints per turn), and a deregistered one is refused."""
    _, before, fp_before = dynamic_tools.tool_catalog(agent, direct=True)
    plugin_tools.register("fake_later", "fakereview")
    _, after, fp_after = dynamic_tools.tool_catalog(agent, direct=True)
    assert "hermes_fake_later" not in before and after["hermes_fake_later"] == "fake_later" and fp_after != fp_before
    from tools.registry import registry
    registry.deregister("fake_later")
    assert _run(agent, after, "hermes_fake_later", {}, "c").refusal == dynamic_tools.NOT_ENABLED


def test_connectors_keep_a_bridge_for_what_cannot_be_listed(agent):
    """Remote connector tools (``connectors__*``) are never registered locally, and MCP servers connected mid-turn
    are reachable only through the bridge: with ``manage_connections`` in scope the trio stays, without a listing
    of the tools that are now listed directly."""
    agent.enabled_toolsets = ["memory", "todo", "fakereview", "connections"]
    import model_tools
    defs = model_tools.get_tool_definitions(enabled_toolsets=agent.enabled_toolsets, quiet_mode=True)
    if "manage_connections" not in {d["function"]["name"] for d in defs}:
        pytest.skip("manage_connections is not available in this environment")
    agent.tools = defs
    agent.valid_tool_names = {d["function"]["name"] for d in defs}
    tools, names, _ = dynamic_tools.tool_catalog(agent, direct=True)
    assert {"hermes_tool_search", "hermes_tool_describe", "hermes_tool_call", "hermes_fake_review"} <= set(names)
    search = next(t for t in tools if t["name"] == "hermes_tool_search")
    assert "fake_review" not in search["description"]
    assert search["description"].startswith("Search remote connector tools")
    call = next(t for t in tools if t["name"] == "hermes_tool_call")
    assert "every other Hermes tool is listed under its own name" in call["description"]


def test_the_kept_bridge_refuses_a_tool_the_catalog_lists_directly(agent, plugin_tools, hooks):
    """So the runtime's permission rules (and the transcript) always see the real tool, never the generic wrapper."""
    agent.enabled_toolsets = ["memory", "todo", "fakereview", "connections"]
    import model_tools
    defs = model_tools.get_tool_definitions(enabled_toolsets=agent.enabled_toolsets, quiet_mode=True)
    if "manage_connections" not in {d["function"]["name"] for d in defs}:
        pytest.skip("manage_connections is not available in this environment")
    agent.tools, agent.valid_tool_names = defs, {d["function"]["name"] for d in defs}
    _, names, _ = dynamic_tools.tool_catalog(agent, direct=True)
    for calls in ([{"name": "fake_review", "arguments": ARGS}], json.dumps([{"name": "fake_review", "arguments": ARGS}]),
                  [{"name": "memory", "arguments": {}}]):
        outcome = _run(agent, names, "hermes_tool_call", {"calls": calls}, "c-listed")
        assert outcome.refusal == dynamic_tools.LISTED_DIRECTLY and outcome.committed == []
    assert outcome.content == "hermes_memory"
    background = dynamic_tools.execute_background(agent, names, "t", "hermes_tool_call",
                                                  {"calls": [{"name": "fake_review", "arguments": ARGS}]}, "bg",
                                                  direct=True)
    assert background.refusal == dynamic_tools.LISTED_DIRECTLY and background.content == "hermes_fake_review"
    assert plugin_tools.ran == [] and hooks.seen == [] and agent.iteration_budget.used == 0
    # What cannot be listed still goes through: a remote connector tool, a tool registered after the catalog.
    assert dynamic_tools._listed_directly(names, "tool_call", {"calls": [
        {"name": "connectors__gmail__send", "arguments": {}}]}) is None
    plugin_tools.register("fake_later", "fakereview")
    later = _run(agent, names, "hermes_tool_call", {"calls": [{"name": "fake_later", "arguments": {}}]}, "c-later")
    assert later.refusal is None and plugin_tools.ran == [("fake_later", {})]
    # The ordinary (Codex) path is untouched: the bridge runs the listed tool as before.
    ordinary = _run(agent, names, "hermes_tool_call", {"calls": [{"name": "fake_review", "arguments": ARGS}]}, "c-o",
                    direct=False)
    assert ordinary.refusal is None and plugin_tools.ran[-1] == ("fake_review", ARGS)


def test_the_host_follows_the_runtime_flag(agent, plugin_tools):
    from agent.native_runtime_host import NativeHost, NativeRuntime

    class Direct(NativeRuntime):
        name = api_mode = "fake_direct"
        direct_tools = True

        def eligible(self, provider, requested_provider=""):
            return True

    class Plain(Direct):
        name = api_mode = "fake_plain"
        direct_tools = False

    direct, plain = NativeHost(agent, Direct()), NativeHost(agent, Plain())
    assert NativeRuntime.direct_tools is False and NativeRuntime.fixed_tools is False
    assert plain.tool_catalog() == dynamic_tools.tool_catalog(agent)
    _, names, _ = direct.tool_catalog()
    assert names["hermes_fake_review"] == "fake_review"
    assert direct.tool_retry_safe(names, "hermes_fake_review") is False  # registered without retry_safe
    assert direct.execute_tool(names, [{"role": "user", "content": "go"}], "t", "hermes_fake_review", ARGS, "h1",
                               []).refusal is None
    assert plain.execute_tool(names, [{"role": "user", "content": "go"}], "t", "hermes_fake_review", ARGS, "h2",
                              []).refusal == dynamic_tools.NOT_ENABLED
    assert direct.execute_background_tool(names, "t", "hermes_fake_review", ARGS, "h3").refusal is None
    assert plugin_tools.ran == [("fake_review", ARGS), ("fake_review", ARGS)]


def fixed(agent, defer=True):
    return dynamic_tools.tool_catalog(agent, direct=True, fixed=True, defer=defer)


def top_level(tools):
    return [t["name"] for t in tools if t.get("type") != "namespace"]


def namespaced(tools):
    return [(ns["name"], t) for ns in tools if ns.get("type") == "namespace" for t in ns["tools"]]


def assert_codex_accepts(tools):
    """The rules of Codex 0.163.0's ``validate_dynamic_tools`` and ``normalize_dynamic_tool_specs`` this catalog could break."""
    typed = {"type" in tool for tool in tools}
    assert len(typed) == 1, "Codex refuses a list mixing canonical and untyped entries"
    for tool in tools:
        if tool.get("type") == "namespace":
            assert 0 < len(tool["name"]) <= 64 and not tool["name"].startswith("mcp")
            assert len(tool["description"]) <= 1024 and tool["tools"]
            assert all(sub["type"] == "function" and sub["deferLoading"] is True for sub in tool["tools"])
        else:
            assert "deferLoading" not in tool, "Codex refuses deferLoading outside a namespace"


def run(agent, names, wire, args, call_id):
    return dynamic_tools.execute(agent, names, [{"role": "user", "content": "go"}], "t", wire, args, call_id, direct=True)


def test_known_tools_are_listed_natively_and_the_curated_cold_ones_deferred(agent):
    """The curated ``tools.deferral.defer`` list decides what is deferred; a plugin tool is not on it."""
    tools, names, _ = fixed(agent)
    assert_codex_accepts(tools)
    assert "hermes_fake_review" in top_level(tools)
    assert [(ns, t["name"]) for ns, t in namespaced(tools)] == [(dynamic_tools.DEFERRED_NAMESPACE, "hermes_todo_list")]
    assert names["hermes_todo_list"] == "todo_list" and names["hermes_fake_review"] == "fake_review"
    assert "hermes_todo_list" not in top_level(tools)
    review = next(t for t in tools if t["name"] == "hermes_fake_review")
    assert review["inputSchema"]["type"] == "object" and "deferLoading" not in review


def test_the_trio_stays_without_connections_for_tools_that_arrive_later(agent):
    """Claude's direct catalog drops the trio here: it can change its list. A frozen thread cannot, so it stays."""
    assert "manage_connections" not in agent.valid_tool_names
    assert not TRIO & set(dynamic_tools.tool_catalog(agent, direct=True)[1])
    tools, names, _ = fixed(agent)
    assert TRIO <= set(names) and TRIO <= set(top_level(tools))


def test_the_trio_describes_only_late_tools_and_names_what_it_no_longer_lists(agent):
    tools, _, _ = fixed(agent)
    described = {t["name"]: t["description"] for t in tools}
    ordinary = next(t for t in dynamic_tools.tool_catalog(agent)[0] if t["name"] == "hermes_tool_search")
    assert len(described["hermes_tool_search"]) < len(ordinary["description"]) + 300
    assert "fake_review" not in described["hermes_tool_search"]  # listed itself: no manifest repeats it
    assert "after this thread started" in described["hermes_tool_call"]
    assert "todo_list" in described["hermes_tool_search"]  # the deferred tool stays discoverable by name


def test_a_plain_catalog_lists_the_same_tools_for_a_route_without_tool_search(agent):
    """``defer=False``: nothing may hide where Codex could not find it again. Same names, nothing deferred, the wire
    form every Codex accepts today, and no sentence about tools it lists itself."""
    tools, names, _ = fixed(agent, defer=False)
    assert_codex_accepts(tools)
    assert not namespaced(tools) and not any("type" in t for t in tools)
    assert names == fixed(agent)[1]
    assert "hermes_todo_list" in top_level(tools)
    described = {t["name"]: t["description"] for t in tools}
    assert "todo_list" not in described["hermes_tool_search"]


def test_the_users_defer_list_replaces_the_curated_one(tmp_path, plugin_tools):
    config = "tools:\n  tool_search:\n    enabled: on\n    defer: [fake_review]\n"
    agent, db = build_agent(tmp_path, ["memory", "todo", "fakereview"], config)
    try:
        tools, _, _ = fixed(agent)
        assert [t["name"] for _, t in namespaced(tools)] == ["hermes_fake_review"]
        assert_codex_accepts(tools)
    finally:
        agent.close()
        db.close()


def test_a_session_with_no_bridge_is_byte_identical_to_the_ordinary_catalog(tmp_path, plugin_tools):
    """Tool Search off: nothing is deferred, nothing can be reached late, so no trio is invented."""
    config = "tools:\n  tool_search:\n    enabled: off\n"
    agent, db = build_agent(tmp_path, ["memory", "todo", "fakereview"], config)
    try:
        assert fixed(agent) == dynamic_tools.tool_catalog(agent)
        assert dynamic_tools.tool_catalog(agent, direct=True) == dynamic_tools.tool_catalog(agent)
        assert not TRIO & set(fixed(agent)[1])
    finally:
        agent.close()
        db.close()


def test_tool_call_reaches_a_tool_that_arrived_after_the_thread_started(agent, plugin_tools, hooks):
    """``names`` is what the thread carries. The new tool is in the session's scope but not in the thread."""
    _, carried, _ = fixed(agent)
    plugin_tools.register(LATE, "fakereview")
    assert "hermes_" + LATE in fixed(agent)[1]  # a catalog built now lists it...
    outcome = run(agent, carried, "hermes_tool_call", {"calls": [{"name": LATE, "arguments": {}}]}, "c1")
    assert outcome.refusal is None, outcome.content  # ...but this thread does not carry it, so the wrapper serves it
    assert (LATE, {}) in plugin_tools.ran and (LATE, {}) in hooks.seen


def test_tool_call_refuses_a_tool_the_thread_carries_listed_or_deferred(agent, plugin_tools, hooks):
    _, carried, _ = fixed(agent)
    for hermes in ("fake_review", "todo_list"):
        hooks.seen.clear()
        outcome = run(agent, carried, "hermes_tool_call", {"calls": [{"name": hermes, "arguments": {}}]}, "c" + hermes)
        assert outcome.refusal == dynamic_tools.LISTED_DIRECTLY and outcome.content == "hermes_" + hermes
        assert not hooks.seen
    assert not plugin_tools.ran


class _Runtime:
    def __init__(self, **flags):
        self.__dict__.update(flags)
    name = "fake"


@pytest.mark.parametrize("flags, kwargs, expected", [
    ({"direct_tools": True, "fixed_tools": True}, {}, {"direct": True, "fixed": True, "defer": True}),
    ({"direct_tools": True, "fixed_tools": True}, {"defer": False}, {"direct": True, "fixed": True, "defer": False}),
    ({"direct_tools": True, "fixed_tools": True}, {"direct": False}, {"direct": False, "fixed": False, "defer": True}),
    ({"direct_tools": True}, {}, {"direct": True, "fixed": False, "defer": True}),
    ({}, {}, {"direct": False, "fixed": False, "defer": True}),
])
def test_the_host_follows_the_runtime_flags(flags, kwargs, expected, monkeypatch):
    """A runtime that opts in gets the fixed catalog; any other gets exactly what it got; a thread that predates the
    change can still ask for the ordinary one."""
    from agent.native_runtime_host import NativeHost
    seen = {}
    monkeypatch.setattr(dynamic_tools, "tool_catalog", lambda agent, **kw: seen.update(kw) or ([], {}, "f"))
    host = NativeHost(SimpleNamespace(), _Runtime(**flags))
    monkeypatch.setattr(NativeHost, "_agent", SimpleNamespace(), raising=True)
    host.tool_catalog(**kwargs)
    assert seen == expected
