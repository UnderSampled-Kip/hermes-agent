"""Upward mail on the gateway's watcher tick: commentary is held for that one tick, then sent verbatim to the controller,
busy or not. Real watcher, completion route and ``send``; a fake adapter stands for the platform."""
import asyncio
import queue
import threading
import types
from unittest.mock import AsyncMock, patch

import pytest

from gateway import run_native_async, run_notifications
from gateway.run import GatewayRunner
from terminal_backends.process_registry import ProcessRegistry
from agent.completion_notices.rendering import format_process_notification
from tests.gateway.test_completion_delivery import AdmittingHandler, _runner, _stop_after_sleeps

KEY = "agent:main:telegram:dm:12345:678"


def mail(text, worker="sa-0-aaaa", parent="sess-1", key=KEY, n=0):
    return {"type": "worker_message", "event_id": f"{worker}-{text}-{n}", "worker": worker, "session_key": key,
            "parent_session_id": parent, "text": f"[WORKER {worker}]\n{text}"}


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import terminal_backends.process_registry as pr_module
    registry = ProcessRegistry()
    monkeypatch.setattr(pr_module, "process_registry", registry)
    registry.completion_queue = queue.Queue()
    adapter = types.SimpleNamespace(handle_message=AdmittingHandler())
    runner = _runner(adapter)
    runner._agent_cache, runner._agent_cache_lock, runner._running_agents = {}, threading.Lock(), {}
    runner._session_key_for_source = lambda _source: KEY

    def tick(ticks=2):
        runner._running = True
        _stop_after_sleeps(monkeypatch, runner, count=ticks, minutes_apart=True)
        monkeypatch.setattr(run_native_async, "time", run_notifications.time)  # one clock for the retry pacing
        asyncio.run(runner._async_delegation_watcher(interval=0))
    return types.SimpleNamespace(q=registry.completion_queue, adapter=adapter, runner=runner, tick=tick)


def texts(world):
    return [call.args[0].text for call in world.adapter.handle_message.await_args_list]


def test_one_tick_sends_one_delivery_per_controller_with_every_word(world):
    world.q.put(mail("reading the tree"))
    world.q.put(mail("  two failures\n  indented", worker="sa-1-bbbb"))
    world.q.put(mail("for another conversation", key="agent:main:telegram:dm:999:1", parent="sess-2"))
    world.tick()
    delivered = texts(world)
    assert len(delivered) == 2
    assert "reading the tree" in delivered[0] and "  two failures\n  indented" in delivered[0]
    assert "for another conversation" in delivered[1]
    assert not any("consolidated" in text for text in delivered)


def test_an_idle_controller_is_woken(world):
    world.q.put(mail("found it"))
    world.tick()
    assert world.adapter.handle_message.await_count == 1


def test_a_busy_hermes_controller_takes_it_in_its_running_turn(world):
    held = []
    agent = types.SimpleNamespace(api_mode="chat_completions", session_id="sess-1", _turn_running=True,
                                  queue_external=held.append)
    world.runner._running_agents[KEY] = agent
    world.q.put(mail("found it"))
    world.tick()
    assert len(held) == 1 and "found it" in held[0]
    world.adapter.handle_message.assert_not_awaited()


def test_mail_the_platform_refused_is_retried_never_dropped(world):
    world.adapter.handle_message.side_effect = [RuntimeError("down"), None]
    world.q.put(mail("found it"))
    world.tick(ticks=3)
    assert world.adapter.handle_message.await_count == 2
    assert world.q.empty()


def test_mail_for_a_conversation_that_ended_is_not_delivered_to_its_successor(world):
    world.q.put(mail("found it"))
    with patch.object(GatewayRunner, "_classify_completion_target", AsyncMock(return_value="terminal")):
        world.tick()
    world.adapter.handle_message.assert_not_awaited()
    assert world.q.empty()


def test_a_tick_keeps_commentary_ahead_of_the_final_it_led_to(world):
    from tests.gateway.test_completion_delivery import _async_event
    world.q.put(mail("nearly there"))
    world.q.put(_async_event("deleg_final"))
    world.tick()
    delivered = texts(world)
    assert "nearly there" in delivered[0] and "Found it" in delivered[1]


def test_graceful_stop_flushes_what_the_window_still_holds(world):
    from gateway.run_native_async import close_released_and_flush
    world.q.put(mail("last words"))
    asyncio.run(close_released_and_flush(world.runner))
    assert "last words" in texts(world)[0]
    assert world.q.empty()


def test_mail_handed_up_says_which_worker_it_was_for(world):
    world.q.put({**mail("late word"), "meant_for": "sa-3-cccc"})
    world.tick()
    assert "sa-3-cccc" in texts(world)[0] and "late word" in texts(world)[0]


def test_cli_and_tui_drains_read_the_same_event_as_verbatim_text():
    assert format_process_notification(mail("found it")) == "[WORKER sa-0-aaaa]\nfound it"


def test_tui_dedup_keeps_two_messages_of_one_worker_apart():
    from tui_gateway.session_notifications import _notification_event_dedup_key
    first, second = mail("one"), mail("two")
    assert _notification_event_dedup_key(first) != _notification_event_dedup_key(second)
