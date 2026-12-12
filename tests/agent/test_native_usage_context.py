"""A native turn's usage can sum its whole tool loop; the context figure is its last request's prompt, not the sum.

Claude Code reports one usage for a turn, summed over every model request in it. A turn of four requests at about
45k tokens each (the gauge read 181,757 right after a compaction to about 44k) is four times its context. The
session counters keep the sum (lifetime tokens); the compressor, the usage anchor and the reported
``last_prompt_tokens`` take the last request's prompt size when the runtime supplies it.
"""
from types import SimpleNamespace

import pytest

from agent.native_runtime_host import NativeHost, NativeRuntime

# The four requests of the post-compaction turn: each one's input + cache read + cache write.
CALLS = (44_384, 44_891, 45_913, 46_569)
SUMMED = {"input_tokens": 40, "output_tokens": 783, "cache_read_tokens": sum(CALLS) - 1_040, "cache_write_tokens": 1_000}


class _Runtime(NativeRuntime):
    name = api_mode = "fake_summing"
    display_name = "FakeSumming"

    def eligible(self, provider, requested_provider=""):
        return False


class _Compressor:
    last_prompt_tokens = 0
    awaiting_real_usage_after_compression = False

    def update_from_response(self, usage):
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", 0)


def _agent():
    counters = {f"session_{key}": 0 for key in ("input_tokens", "output_tokens", "cache_read_tokens",
                                                 "cache_write_tokens", "reasoning_tokens", "prompt_tokens",
                                                 "completion_tokens", "total_tokens")}
    return SimpleNamespace(model="m", provider="p", base_url="", api_key="", session_api_calls=0,
                           session_estimated_cost_usd=0.0, context_compressor=_Compressor(), _session_db=None,
                           session_id="s", **counters)


@pytest.mark.parametrize("billing", ["unknown", "estimated"])
def test_context_is_the_last_request_and_the_counters_keep_the_sum(billing):
    agent = _agent()
    runtime = _Runtime()
    runtime.billing = billing
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "done"}]
    out = NativeHost(agent, runtime).record_usage(dict(SUMMED), messages, last_prompt_tokens=CALLS[-1])
    assert out["last_prompt_tokens"] == CALLS[-1] == agent.context_compressor.last_prompt_tokens
    assert agent._usage_anchor["prompt_tokens"] == CALLS[-1]
    assert out["prompt_tokens"] == sum(CALLS) == agent.session_prompt_tokens
    assert agent.session_cache_read_tokens == SUMMED["cache_read_tokens"]


@pytest.mark.parametrize("billing", ["unknown", "estimated"])
def test_without_a_last_request_size_the_usage_is_one_request(billing):
    agent = _agent()
    runtime = _Runtime()
    runtime.billing = billing
    out = NativeHost(agent, runtime).record_usage(dict(SUMMED), [{"role": "user", "content": "hi"}])
    assert out["last_prompt_tokens"] == sum(CALLS) == agent.context_compressor.last_prompt_tokens
    for bogus in (0, -5, True, "46569"):
        assert NativeHost(_agent(), runtime).record_usage(
            dict(SUMMED), [], last_prompt_tokens=bogus)["last_prompt_tokens"] == sum(CALLS)


def test_a_runtime_reported_window_is_confirmed_for_the_route():
    """As upstream's app-server path (7e3c0629cbb): the window the runtime reported for the turn's route is a source,
    not a guess, so the idle context read may keep it."""
    from agent.context_default_record import was_context_confirmed
    agent = _agent()
    agent.context_compressor.model, agent.context_compressor.base_url = "gpt-test", "https://example.invalid/v1"
    runtime = _Runtime()
    runtime.billing = "estimated"
    NativeHost(agent, runtime).record_usage(dict(SUMMED), [], context_window=258_400)
    assert agent.context_compressor.context_length == 258_400
    assert was_context_confirmed(258_400, "gpt-test", "https://example.invalid/v1")
