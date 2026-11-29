"""A native Claude/Codex permission ask during a real /v1/runs turn reaches the Runs client and honors its answer.

No approval predicate is mocked: the turn runs through the real Runs executor (api_server platform, the stock
notifier, ``POST /v1/runs/{id}/approval``) and the agent resolves the callback exactly as the runtimes do, then asks
from a pooled worker the way ``ClaudeCodeSession._on_worker`` does."""
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from agent.transports.native_approval import resolve_approval_callback
from gateway.session_context import clear_session_vars, set_session_vars
from tests.gateway.test_api_server_runs import _create_runs_app, _make_adapter
from tests.waiting import async_wait_until
from approval import gate as approval_mod
from approval import context as approval_context
from tools.context import acting_for_tid, set_interrupt
from tools.context import propagate_context_to_thread


@pytest.fixture(autouse=True)
def _gateway_ask_env(monkeypatch):
    # start_gateway() sets this process-wide; every Runs turn in a live gateway sees it.
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")


def _native_ask_agent(seen: dict):
    """An agent whose turn asks one native permission the way the runtime does, then reports the answer."""
    agent = MagicMock()
    agent.session_prompt_tokens = agent.session_completion_tokens = agent.session_total_tokens = 0
    owner = {}

    def run_conversation(**kwargs):
        owner["tid"] = threading.get_ident()
        callback = resolve_approval_callback()
        seen["callback_resolved"] = callback is not None
        if callback is None:
            return {"final_response": "no-surface"}
        owner_tid = owner["tid"]

        def ask():
            acting_for_tid.set(owner_tid)
            return callback("Edit /work/file.txt", "Claude Code requests Edit", allow_permanent=False)

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                seen["answer"] = pool.submit(propagate_context_to_thread(ask)).result(timeout=20)
        finally:
            set_interrupt(False, owner_tid)  # thread ids are reused; the real turn clears its flag too
        return {"final_response": f"answer={seen['answer']}"}

    agent.run_conversation.side_effect = run_conversation
    agent.interrupt.side_effect = lambda message=None: set_interrupt(True, owner["tid"], reason="Stop requested")
    return agent


async def _start_and_await_ask(cli, adapter):
    response = await cli.post("/v1/runs", json={"input": "go"})
    assert response.status == 202
    run_id = (await response.json())["run_id"]
    status = await async_wait_until(
        lambda: adapter._run_statuses.get(run_id, {}).get("status") == "waiting_for_approval"
        and adapter._run_statuses[run_id], what="approval.request")
    return run_id, status["approval"]


async def _finished(adapter, run_id):
    return await async_wait_until(
        lambda: adapter._run_statuses[run_id]["status"] in {"completed", "failed", "cancelled", "stopped"}
        and adapter._run_statuses[run_id], timeout=20, what="run end")


@pytest.mark.asyncio
@pytest.mark.parametrize("choice,answer", [("once", "once"), ("deny", "deny")])
async def test_runs_client_answers_a_native_permission_ask(choice, answer):
    adapter, seen = _make_adapter(), {}
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=_native_ask_agent(seen)):
            run_id, event = await _start_and_await_ask(cli, adapter)
            assert event["pattern_key"] == "native_runtime_permission"
            assert event["allow_session"] is False and event["allow_permanent"] is False
            assert event["choices"] == ["once", "deny"]
            posted = await cli.post(f"/v1/runs/{run_id}/approval",
                                    json={"request_id": event["request_id"], "choice": choice})
            assert posted.status == 200
            assert (await _finished(adapter, run_id))["status"] == "completed"
    assert seen["answer"] == answer


@pytest.mark.asyncio
async def test_stopping_the_run_withdraws_a_pending_native_ask_without_a_user_denial():
    adapter, seen = _make_adapter(), {}
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=_native_ask_agent(seen)):
            run_id, _ = await _start_and_await_ask(cli, adapter)
            assert (await cli.post(f"/v1/runs/{run_id}/stop")).status == 200
            await _finished(adapter, run_id)
    assert seen["answer"] == "unavailable"


@pytest.mark.asyncio
async def test_unanswered_native_ask_times_out_closed(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 1)
    adapter, seen = _make_adapter(), {}
    async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
        with patch.object(adapter, "_create_agent", return_value=_native_ask_agent(seen)):
            run_id, event = await _start_and_await_ask(cli, adapter)
            await _finished(adapter, run_id)
            late = await cli.post(f"/v1/runs/{run_id}/approval",
                                  json={"request_id": event["request_id"], "choice": "once"})
            assert late.status == 409  # an expired request is never revived
    assert seen["answer"] == "timeout"


@pytest.mark.parametrize("platform,notifier,cron,resolved", [
    ("api_server", False, "", False),    # plain API chat, no notifier: nobody can answer
    ("api_server", True, "1", False),    # cron binds a platform for delivery only
    ("webhook", True, "", False),        # notifier-blind: the registered notifier answers nothing
    ("api_server", True, "", True),      # the Runs shape
])
def test_only_an_answerable_run_gets_a_callback(platform, notifier, cron, resolved):
    key = f"{platform}:native-ask"
    tokens = set_session_vars(platform=platform, session_key=key, cron_session=cron)
    key_token = approval_context.set_current_session_key(key)
    if notifier:
        approval_mod.register_gateway_notify(key, lambda data: None)
    try:
        assert (resolve_approval_callback() is not None) is resolved
    finally:
        approval_mod.unregister_gateway_notify(key)
        approval_context.reset_current_session_key(key_token)
        clear_session_vars(tokens)
