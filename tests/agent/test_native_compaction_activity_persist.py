"""A native runtime's compaction keeps upstream's background-compaction rule (#166359): a ``cache_expiry`` pass, or an
``idle`` pass outside a live turn, keeps the in-memory liveness heartbeat without advancing durable session recency."""
from types import SimpleNamespace

import pytest

from agent import conversation_compression
from agent.native_runtime_host import _NativeCompaction


@pytest.mark.parametrize("trigger, lease, persists", [
    ("cache_expiry", None, False), ("idle", None, False), ("idle", "turn-1", True), ("preflight", None, True),
    (None, None, True),
])
def test_native_compaction_heartbeat_persists_activity_as_ordinary_compaction(monkeypatch, trigger, lease, persists):
    started = []

    class _Heartbeat:
        def __init__(self, agent, **kw):
            started.append(kw)

        def start(self):
            return self

        def stop(self, desc):
            pass

    monkeypatch.setattr(conversation_compression, "_CompressionActivityHeartbeat", _Heartbeat)
    agent = SimpleNamespace(_emit_status=lambda *_: None, _active_session_turn_lease_holder=lease)
    attempt = _NativeCompaction(agent, SimpleNamespace(), messages=[], system_message=None, started_at=0.0,
                                attempt_seed={"trigger_source": trigger} if trigger else {})
    attempt.begin()
    attempt.end(True)
    assert started[0].get("persist_activity", True) is persists
