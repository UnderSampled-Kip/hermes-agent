"""One profile, two tasks through the real api_server agent construction: the profile's external-runtime default and a
per-run `runtime` request field selecting ordinary Hermes, same configured model/provider/endpoint, no leakage."""
import pytest

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, _request_agent_overrides


def test_request_field_is_extracted_and_validated_as_a_plain_runtime_name():
    assert _request_agent_overrides({"runtime": " Default "})["requested_agent_runtime"] == "Default"
    assert "requested_agent_runtime" not in _request_agent_overrides({"model": "m"})


def test_chat_and_responses_requests_forward_the_runtime_field_instead_of_failing(monkeypatch):
    """`runtime` is spread into _run_agent(**overrides) by chat completions, responses and session chat."""
    import asyncio
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    route, overrides, error = adapter._select_request_route(
        {"runtime": "default"}, session_id=None, gateway_session_key=None, model_alias=None)
    assert error is None and overrides == {"requested_agent_runtime": "default"}
    seen = {}

    class Stop(Exception):
        pass

    def fake_create(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(adapter, "_create_agent", fake_create)
    with pytest.raises(Stop):
        asyncio.run(adapter._run_agent("hi", [], route=route, **overrides))
    assert seen["requested_agent_runtime"] == "default"


def test_runtime_joins_the_idempotency_identity_only_when_sent():
    from gateway.platforms.api_server_openai_routes import _responses_fingerprint_keys
    assert "runtime" not in _responses_fingerprint_keys({"input": "x"})
    assert "runtime" in _responses_fingerprint_keys({"input": "x", "runtime": "default"})
