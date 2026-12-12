"""A native background worker's prompt (fenced by its lease) and the running turn's prompt are pending at once: answering
either leaves the other pending. The lease prompt's answer carries its own, older generation, which must not prune the
running turn's prompt. Synthetic approval queue; the controls are the real ones."""
import threading
import pytest

from gateway import session_pending_controls as pending_controls


class _Route:  # a native waiter's route (hashable, as the real ones are)
    def __init__(self, name):
        self.name = name


class _Events:
    def __init__(self):
        self.lock, self.published = threading.RLock(), []

    def publish(self, session_id, payload, *, event_type):
        self.published.append((event_type, payload["prompt_id"]))


@pytest.fixture
def controls(monkeypatch):
    queue = {}  # route -> pending request ids (the native waiters)
    monkeypatch.setattr(pending_controls, "list_gateway_approvals", lambda route: [{"request_id": r} for r in queue.get(route, ())])

    def resolve(route, choice, request_id):
        queue[route].remove(request_id)
        return True
    monkeypatch.setattr(pending_controls, "resolve_gateway_approval", resolve)
    monkeypatch.setattr("gateway.run._redact_approval_command", lambda text: text, raising=False)
    pc = pending_controls.PendingControls(_Events())
    foreground, background = _Route("fg"), _Route("bg")
    queue[foreground], queue[background] = ["fg-1"], ["bg-1"]
    pc.register("s", background, 1, {"request_id": "bg-1", "command": "rm x"}, lease_id="lease-1")
    pc.register("s", foreground, 2, {"request_id": "fg-1", "command": "ls"})
    return pc


def test_answering_the_lease_prompt_keeps_the_running_turns_prompt(controls):
    assert controls.respond("s", 1, "bg-1", {"choice": "once"})["status"] == "resolved"
    assert [p["prompt_id"] for p in controls.snapshot("s", 2)] == ["fg-1"]
    assert ("approval.settled", "fg-1") not in controls.events.published


def test_answering_the_running_turns_prompt_keeps_the_lease_prompt(controls):
    assert controls.respond("s", 2, "fg-1", {"choice": "deny"})["status"] == "resolved"
    assert [p["prompt_id"] for p in controls.snapshot("s", 2)] == ["bg-1"]


def test_an_older_turns_prompt_is_still_settled_by_the_running_generation(controls, monkeypatch):
    stale = _Route("old")
    monkeypatch.setattr(pending_controls, "list_gateway_approvals", lambda route: [{"request_id": "old-1"}] if route is stale else
                        [{"request_id": r} for r in ({"fg": ["fg-1"], "bg": ["bg-1"]}[route.name])])
    controls.register("s", stale, 1, {"request_id": "old-1", "command": "x"})
    assert sorted(p["prompt_id"] for p in controls.snapshot("s", 2)) == ["bg-1", "fg-1"]
