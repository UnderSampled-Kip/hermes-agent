"""Controlled native vendor reply through the real host dispatch and persistence boundary."""
from types import SimpleNamespace

from agent import agent_runtime
from agent.native_runtime_host import NativeRuntime
from agent.runtime_turn_result import turn_result

MODE = "native_reply_probe"


def install_native_reply(monkeypatch, text, *, error=None, commentary=None):
    class ReplyRuntime(NativeRuntime):
        name = api_mode = MODE
        session_attr = "_reply_probe_session"

        def eligible(self, provider, requested_provider=""):
            return True

        def run_native_turn(self, host, *, messages, original_user_message, should_review_memory=False,
                            progress=None, **turn):
            rows = ([{"role": "assistant", "content": commentary}] if commentary else [])
            rows.append({"role": "assistant", "content": text})
            native = SimpleNamespace(final_text=text, projected_messages=rows, error=error)
            if progress is not None:
                progress.text(text)
            persisted = host.persist(native, messages)
            host.after_turn(tool_iterations=0, final_text=native.final_text, completed=error is None,
                            interrupted=False, original_user_message=original_user_message,
                            messages=messages, review_memory=should_review_memory)
            return turn_result((False, None), messages, api_calls=1, completed=error is None, error=error,
                               final_response=native.final_text, agent_persisted=persisted)

    monkeypatch.setitem(agent_runtime._REGISTRY, MODE, ReplyRuntime())
