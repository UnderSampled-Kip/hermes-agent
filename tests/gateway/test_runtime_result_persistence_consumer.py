"""The gateway's transcript writer honours the settled ``agent_persisted`` of a runtime turn result exactly once.

``True`` (the runtime, or the host at dispatch, already wrote the rows to the session DB): the gateway writes nothing
to the DB. ``False`` (nothing wrote them, e.g. the agent has no DB): the gateway writes them once, even on redelivery.
Dispatch (agent/runtime_turn_result.py) always settles the key for an external runtime, so the gateway's own
absent-key defaults never decide a runtime turn."""
import asyncio


def _persist(tmp_path, agent_persisted, redeliver=2):
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    from persistence_assembly import close_stores_under

    async def check():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        runner._session_db = object()

        async def noop(*args, **kwargs):
            return None

        runner._refresh_agent_cache_message_count = noop
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", user_id="u")
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        db = store._persistence_for_key(entry.session_key)
        messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "ok"}]
        result = {"completed": True, "final_response": "ok", "messages": messages, "history_offset": 0,
                  "last_prompt_tokens": 0, "agent_persisted": agent_persisted}
        for _ in range(redeliver):
            await runner._hmwa_persist_turn_transcript(
                event=MessageEvent(text="hello", source=source, message_id="m-1"), source=source, session_entry=entry,
                session_key=entry.session_key, agent_result=result, agent_messages=messages,
                prepared=runner._PreparedTurn([], "", "hello", None, None, None, sid, "o"), response="ok",
                agent_failed_early=False, hidden_reasoning_incomplete=False, is_context_overflow_failure=False)
        rows = [m.role for m in db.messages.read_transcript(sid) if m.role != "session_meta"]
        close_stores_under(tmp_path)
        return rows

    return asyncio.run(check())


def test_settled_true_makes_the_gateway_skip_its_db_write(tmp_path):
    assert _persist(tmp_path, True) == []


def test_settled_false_is_written_by_the_gateway_once_per_delivery(tmp_path):
    assert _persist(tmp_path, False, redeliver=1) == ["user", "assistant"]
