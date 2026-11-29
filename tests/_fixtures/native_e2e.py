"""What the whole-turn runtime selection suites share: core's, and the Codex and Claude Code plugins'.

Real: ``config.yaml`` -> ``load_config`` -> ``resolve_runtime_provider`` -> ``AIAgent`` -> ``AgentRuntime`` dispatch ->
host tool executor / approval bridge -> ``SessionDB``. Fake: only the external transports each suite brings. Fixture API
keys are synthetic and never leave the process."""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

LEDGER = "ORCHID-LEDGER-LINE"
CONTEXT = "NATIVE-TURN-CONTEXT capacity: anthropic week 8% fresh"
NO_AUX = "auxiliary:\n  title_generation:\n    enabled: false\n"   # no side-LLM call may follow a turn
NO_TOOL_SEARCH = "tools:\n  tool_search:\n    enabled: off\n"       # session_search stays a direct, schema-visible tool
RECALL_FACT, TAIL_FACT = "The vault passphrase is ZEPHYR-4471-QUARTZ.", "The late marker is LATERALPINE-88."


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch):
    """Nothing here may leave the machine: a synthetic key reaching a real endpoint is a test bug, not a skip."""
    import socket
    real_connect = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else ""
        if self.family in (socket.AF_INET, socket.AF_INET6) and host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"test attempted a non-loopback connection to {address!r}")
        return real_connect(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)


class Host:
    """Profile homes + the way a CLI/gateway turn is built: resolve the route from config, one fresh agent per turn."""

    def __init__(self, tmp_path, monkeypatch, codex=None) -> None:
        self.tmp, self.mp, self.dbs = tmp_path, monkeypatch, {}
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-synthetic-fixture")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-synthetic-fixture")
        self.codex = codex or SimpleNamespace(bin=tmp_path / "codex" / "bin" / "codex")  # never spawned without a plugin
        (tmp_path / "ledger.txt").write_text(LEDGER + "\n", encoding="utf-8")
        self.read_args = {"path": str(tmp_path / "ledger.txt")}
        self.home = None

    def load_plugins(self, home) -> None:
        """Plugins are per profile: a plugin suite installs, enables and loads its own for the profile in use."""

    def profile(self, name: str, config: str):
        home = self.tmp / "profiles" / name
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text(config.replace("@CODEX@", str(self.codex.bin)) + NO_AUX, encoding="utf-8")
        return home

    def use(self, home):
        """Make ``home`` the process' active profile (what ``hermes -p`` / a gateway profile scope binds)."""
        from hermes_state import SessionDB
        self.mp.setenv("HERMES_HOME", str(home))
        self.home = home
        self.load_plugins(home)
        if home not in self.dbs:
            self.dbs[home] = SessionDB(db_path=home / "state.db")
        return self.dbs[home]

    def agent(self, session_id: str, *, provider: str | None = None, runtime: str | None = None, model: str | None = None,
              toolsets=("file",)):
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from run_agent import AIAgent
        model_cfg = load_config().get("model") or {}
        model = model or model_cfg.get("default") or ""
        requested = provider or model_cfg.get("provider")
        route = resolve_runtime_provider(requested=requested, target_model=model, runtime_selection=runtime)
        agent = AIAgent(
            model=model, provider=route["provider"], requested_provider=requested,
            api_key=route["api_key"], base_url=route["base_url"], api_mode=route["api_mode"],
            session_id=session_id, session_db=self.dbs[self.home], platform="cli", quiet_mode=True,
            skip_context_files=True, skip_memory=True, enabled_toolsets=list(toolsets))
        agent._spawn_background_review = lambda **kw: None
        return agent

    def turn(self, session_id: str, text: str, **route) -> dict[str, Any]:
        db = self.dbs[self.home]
        agent = self.agent(session_id, **route)
        try:
            return agent.run_conversation(text, conversation_history=db.get_messages_as_conversation(session_id))
        finally:
            agent.close()

    def rows(self, session_id: str) -> list[dict]:
        return self.dbs[self.home].get_messages_as_conversation(session_id)


def hosted(host: Host):
    """The body of a suite's ``host`` fixture."""
    from tools.terminal_tool import set_approval_callback
    set_approval_callback(None)
    yield host
    set_approval_callback(None)
    for db in host.dbs.values():
        db.close()


def tool_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """(assistant tool_call, its tool-result row) pairs; every result must pair with exactly one call id."""
    calls = {c["id"]: c for r in rows if r["role"] == "assistant" for c in r.get("tool_calls") or []}
    results = [r for r in rows if r["role"] == "tool"]
    assert sorted(calls) == sorted(r["tool_call_id"] for r in results), (list(calls), [r["tool_call_id"] for r in results])
    return [(calls[r["tool_call_id"]], r) for r in results]


class Approver:
    """The attended CLI's approval callback, registered the way the CLI registers it (per-thread slot)."""

    def __init__(self, *choices: str) -> None:
        self.choices, self.asked = list(choices), []

    def __call__(self, command, description, *, allow_permanent=True):
        self.asked.append((command, allow_permanent))
        return self.choices.pop(0)


def attend(approver: Approver | None):
    from tools.terminal_tool import set_approval_callback
    set_approval_callback(approver)


def long_transcript(db, session_id: str = "long", rows: int = 100) -> tuple[int, int]:
    """A canonical session whose old middle (the fact) falls outside the 32k seed tail; returns (fact id, tail-fact id)."""
    db.create_session(session_id, source="cli")
    for i in range(rows):
        text = {30: RECALL_FACT, 95: TAIL_FACT}.get(i, f"filler turn {i}") + " " + "lorem ipsum " * 75
        db.append_message(session_id, "user" if i % 2 == 0 else "assistant", text)
    by_text = {r["content"][:12]: r["id"] for r in db.get_messages(session_id)}
    return by_text[RECALL_FACT[:12]], by_text[TAIL_FACT[:12]]


def recall_calls(fact_id: int, tail_id: int, session_id: str = "long") -> list[tuple[str, dict]]:
    return [("find", {"query": "ZEPHYR"}), ("read", {"session_id": session_id, "around_message_id": fact_id, "window": 2}),
            ("tail-find", {"query": "LATERALPINE"}), ("tail-read", {"session_id": session_id, "around_message_id": tail_id})]


def assert_recalled(outcomes: list[tuple[bool, str]], fact_id: int, session_id: str = "long") -> None:
    (ok_find, find), (ok_read, read), (ok_tail, tail_find), (ok_tail_read, tail_read) = outcomes
    hit, = json.loads(find)["results"]
    assert ok_find and hit["session_id"] == session_id and hit["match_message_id"] == fact_id
    assert ok_read and RECALL_FACT in read                                    # the genuine stored row, via scroll
    assert ok_tail and json.loads(tail_find)["results"] == []                 # what the seed delivered stays guarded
    assert not ok_tail_read and "already in your active context" in tail_read


@pytest.fixture
def turn_context_hook(host):
    """Register a real ``pre_llm_call`` callback (what a plugin does) on the ACTIVE profile's plugin manager.
    Call it after ``host.use``: each profile home has its own manager. Returns the callback's recorded calls."""
    from hermes_cli.plugins import get_plugin_manager
    registered: list[tuple[list, Any]] = []

    def register() -> list[dict]:
        calls: list[dict] = []

        def callback(**kwargs):
            calls.append(kwargs)
            return {"context": CONTEXT}
        hooks = get_plugin_manager()._hooks.setdefault("pre_llm_call", [])
        hooks.append(callback)
        registered.append((hooks, callback))
        return calls
    yield register
    for hooks, callback in registered:
        hooks.remove(callback)


def user_rows(host, sid: str) -> list:
    return [r["content"] for r in host.rows(sid) if r["role"] == "user"]


def turn_with_notices(host, session_id: str, text: str, **route) -> tuple[dict, list[str]]:
    notices: list[str] = []
    agent = host.agent(session_id, **route)
    agent.status_callback = lambda kind, message: notices.append(str(message)) if kind == "lifecycle" else None
    try:
        return agent.run_conversation(text, conversation_history=host.rows(session_id)), notices
    finally:
        agent.close()
