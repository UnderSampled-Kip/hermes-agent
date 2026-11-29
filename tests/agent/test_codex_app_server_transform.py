"""Native replies obey upstream's transform-before-first-persistence contract.

The vendor is controlled; AIAgent dispatch, plugin discovery, output hooks and persistence are real.
"""
import os
from pathlib import Path
from unittest.mock import MagicMock

from tests._fixtures.native_reply import MODE, install_native_reply
from tests.fakes.redactor_plugin import RAW, REWRITE, redactor_home


def test_native_reply_is_rewritten_before_it_is_returned_or_stored(monkeypatch):
    from hermes_cli import plugins
    from run_agent import AIAgent

    redactor_home(Path(os.environ["HERMES_HOME"]), "http://127.0.0.1:9/v1", hold=False)
    plugins._reset_plugin_managers_for_tests()
    install_native_reply(monkeypatch, RAW)
    try:
        agent = AIAgent(api_mode=MODE, provider="custom", api_key="sk-fake", model="fake-model",
                        base_url="http://127.0.0.1:9/v1", quiet_mode=True, skip_memory=True,
                        skip_context_files=True, enabled_toolsets=[])
        agent._sync_external_memory_for_turn = MagicMock()
        result = agent.run_conversation("config?")
        assert result["final_response"] == REWRITE
        assert result["response_transformed"] is True and result["pre_transform_response"] == RAW
        assert [m["content"] for m in result["messages"] if m["role"] == "assistant"] == [REWRITE]
        assert agent._sync_external_memory_for_turn.call_args.kwargs["final_response"] == REWRITE
        agent.close()
    finally:
        plugins._reset_plugin_managers_for_tests()
