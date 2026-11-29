"""A runtime whose tool list is frozen at session start (Codex's ``dynamicTools``) lists the tools known then natively.

Codex accepts ``dynamicTools`` on ``thread/start`` only (rust-v0.163.0 ``thread_processor.rs``, ``session/mod.rs``), so
``NativeRuntime.fixed_tools`` lists what is known at start and keeps ``tool_search``/``tool_describe``/``tool_call`` for
what arrives later. Hermes' curated cold tools go into a ``deferLoading`` namespace: Codex refuses ``deferLoading`` on a
top-level function, and refuses a list that mixes typed and untyped entries (``normalize_dynamic_tool_specs``).

Real: ``AIAgent``, toolsets, Tool Search assembly, ``SessionDB``, the sequential executor, ``model_tools`` dispatch.
Fake: plugin tools registered in the real registry, and the pre_tool_call hook dispatcher (a recorder).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.transports import dynamic_tools

TRIO = {"hermes_tool_search", "hermes_tool_describe", "hermes_tool_call"}
LATE = "fake_late"


@pytest.fixture
def plugin_tools():
    """Plugin tools in the real registry, removed afterwards."""
    from tools.registry import registry
    ran, added = [], []

    def register(name, toolset):
        def handler(args, task_id=None, **kw):
            ran.append((name, dict(args)))
            return json.dumps({"ok": True, "tool": name, "args": args})
        registry.register(name=name, toolset=toolset, handler=handler, schema={
            "name": name, "description": f"{name} tool", "parameters": {"type": "object", "properties": {}}})
        added.append(name)
    register("fake_review", "fakereview")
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
    from hermes_cli import plugins
    seen = []
    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks",
                        lambda tool_name, args, **kw: (seen.append((tool_name, dict(args or {}))), (None, None))[1])
    return seen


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
    """The curated ``tools.tool_search.defer`` list decides what is deferred; a plugin tool is not on it."""
    tools, names, _ = fixed(agent)
    assert_codex_accepts(tools)
    assert "hermes_fake_review" in top_level(tools)
    assert [(ns, t["name"]) for ns, t in namespaced(tools)] == [(dynamic_tools.DEFERRED_NAMESPACE, "hermes_todo_list")]
    assert names["hermes_todo_list"] == "todo_list" and names["hermes_fake_review"] == "fake_review"
    assert "hermes_todo_list" not in top_level(tools)
    review = next(t for t in tools if t["name"] == "hermes_fake_review")
    assert review["inputSchema"]["type"] == "object" and "deferLoading" not in review


def test_the_eager_tools_keep_their_order_at_the_head(agent):
    """A model's prompt prefix follows the catalog order: the tools every session lists stay first and in order."""
    ordinary = [t["name"] for t in dynamic_tools.tool_catalog(agent)[0] if t["name"] not in TRIO]
    assert top_level(fixed(agent)[0])[:len(ordinary)] == ordinary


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
        assert not TRIO & set(fixed(agent)[1])
    finally:
        agent.close()
        db.close()


def test_a_deferred_tool_runs_under_its_own_name_with_the_same_hooks(agent, plugin_tools, hooks):
    _, names, _ = fixed(agent)
    outcome = run(agent, names, "hermes_todo_list", {}, "c1")
    assert outcome.refusal is None
    assert ("todo_list", {}) in hooks


def test_tool_call_reaches_a_tool_that_arrived_after_the_thread_started(agent, plugin_tools, hooks):
    """``names`` is what the thread carries. The new tool is in the session's scope but not in the thread."""
    _, carried, _ = fixed(agent)
    plugin_tools.register(LATE, "fakereview")
    assert "hermes_" + LATE in fixed(agent)[1]  # a catalog built now lists it...
    outcome = run(agent, carried, "hermes_tool_call", {"calls": [{"name": LATE, "arguments": {}}]}, "c1")
    assert outcome.refusal is None, outcome.content  # ...but this thread does not carry it, so the wrapper serves it
    assert (LATE, {}) in plugin_tools.ran and (LATE, {}) in hooks


def test_tool_call_refuses_a_tool_the_thread_carries_listed_or_deferred(agent, plugin_tools, hooks):
    _, carried, _ = fixed(agent)
    for hermes in ("fake_review", "todo_list"):
        hooks.clear()
        outcome = run(agent, carried, "hermes_tool_call", {"calls": [{"name": hermes, "arguments": {}}]}, "c" + hermes)
        assert outcome.refusal == dynamic_tools.LISTED_DIRECTLY and outcome.content == "hermes_" + hermes
        assert not hooks
    assert not plugin_tools.ran


def test_a_thread_started_before_this_change_keeps_its_wrapper(agent, plugin_tools, hooks):
    """An older thread carries the ordinary list: its ``tool_call`` is its only way to these tools, on a direct host too."""
    _, carried, _ = dynamic_tools.tool_catalog(agent)
    outcome = run(agent, carried, "hermes_tool_call", {"calls": [{"name": "fake_review", "arguments": {}}]}, "c1")
    assert outcome.refusal is None, outcome.content
    assert ("fake_review", {}) in plugin_tools.ran


def test_a_carried_tool_the_session_lost_is_refused_at_call_time(agent, plugin_tools):
    _, carried, _ = fixed(agent)
    agent.enabled_toolsets = ["memory"]
    assert run(agent, carried, "hermes_fake_review", {}, "c1").refusal == dynamic_tools.NOT_ENABLED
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


def test_a_fixed_catalog_is_opt_in_on_the_runtime_class():
    from agent.native_runtime_host import NativeRuntime
    assert NativeRuntime.fixed_tools is False
