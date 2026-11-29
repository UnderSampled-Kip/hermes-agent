"""Outside the gateway, Matrix sends must use the gateway's client: a second Olm machine on the same
crypto.db forks the Olm ratchet and loses room keys."""
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import patch

from gateway.outbound.senders import _send_matrix_via_adapter


def _send(monkeypatch, answer, *, connected=True, runner=None):
    built = []

    class EphemeralAdapter:
        fatal_error_message = "Matrix crypto store is in use by another process"

        def __init__(self, config):
            built.append(self)

        async def connect(self):
            return connected

        async def disconnect(self):
            pass

        async def send(self, chat_id, message, metadata=None):
            return SimpleNamespace(success=True, message_id="$ephemeral")

    asked = []

    def query(home, verb, **kwargs):
        asked.append((verb, kwargs["params"]))
        return answer

    monkeypatch.setattr("gateway.control_socket.query_gateway_control", query)
    with patch("gateway.outbound.senders._live_adapter", return_value=(runner, None)), patch.dict(
        sys.modules, {"plugins.platforms.matrix.adapter": SimpleNamespace(MatrixAdapter=EphemeralAdapter)}
    ):
        result = asyncio.run(_send_matrix_via_adapter(
            SimpleNamespace(enabled=True, token="tok", extra={}), "!room:example.com", "hello"))
    return result, built, asked


def test_live_gateway_sends_and_no_second_client_starts(monkeypatch):
    delivered = {"success": True, "platform": "matrix", "chat_id": "!room:example.com", "message_id": "$gw"}
    result, built, asked = _send(monkeypatch, {"handled": True, "result": delivered})
    assert result == delivered
    assert built == []
    assert asked[0][0] == "platform-send"
    assert asked[0][1]["chat_id"] == "!room:example.com"


def test_gateway_send_failure_is_not_retried_on_a_second_client(monkeypatch):
    result, built, _ = _send(monkeypatch, {"handled": True, "result": {"error": "Matrix send failed: boom"}})
    assert "boom" in result["error"]
    assert built == []


def test_no_gateway_uses_the_one_shot_client(monkeypatch):
    result, built, _ = _send(monkeypatch, None)
    assert result["message_id"] == "$ephemeral"
    assert len(built) == 1


def test_gateway_that_declines_falls_to_the_one_shot_client(monkeypatch):
    result, built, _ = _send(monkeypatch, {"handled": False, "reason": "adapter_unavailable"})
    assert result["message_id"] == "$ephemeral"
    assert len(built) == 1


def test_refused_one_shot_client_reports_why(monkeypatch):
    result, _, _ = _send(monkeypatch, None, connected=False)
    assert "in use by another process" in result["error"]


def test_inside_the_gateway_a_missing_adapter_never_asks_itself(monkeypatch):
    _, _, asked = _send(monkeypatch, None, runner=SimpleNamespace())
    assert asked == []
