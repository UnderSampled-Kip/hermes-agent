"""A room controller is named by the host, not by text it writes.

A same-user plugin that supervises a room declares a ``client`` when it mints its bootstrap ticket. The
host carries that through the authenticated connection and stamps it as the ``message.user`` actor, so
members read ``User (client:...)`` from the event while Desktop stays ``User (user)``.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.runtime_bootstrap import TicketStore, _PURPOSE_CAPABILITIES
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.tui_gateway.test_hosted_room_service import (
    HostedRoomService, _PromptRecordingRPC, _server, _wait_for)

CLIENT = "agent_link:kip-conversation"


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    """A store handle on the test home, closed at teardown."""
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def _mint(tmp_path, **extra):
    server = GatewayControlServer(tmp_path)
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path)}))
    params = {"profile_id": str(tmp_path), "instance_id": "inst-1", "purpose": "interactive", "scope": "host", **extra}
    line = json.dumps({"protocol": 1, "id": 1, "verb": "session-ticket", "params": params}).encode()
    return server, json.loads(server.handle_request_line(line, peer_subject="uid:501"))


def test_ticket_carries_a_valid_client_and_rejects_a_malformed_one(tmp_path):
    server, response = _mint(tmp_path, client=CLIENT)
    grant = server.ticket_store.redeem(response["result"]["ticket"], profile_id=None, purpose="interactive")
    assert grant["client"] == CLIENT
    assert grant["capabilities"] == _PURPOSE_CAPABILITIES["interactive"]  # naming a client widens nothing

    plain_server, plain = _mint(tmp_path)
    plain_grant = plain_server.ticket_store.redeem(plain["result"]["ticket"], profile_id=None, purpose="interactive")
    assert "client" not in plain_grant
    for bad in ("", "has space", "[Controller]", "x" * 65, 7):
        assert _mint(tmp_path, client=bad)[1]["ok"] is False, bad


def test_only_the_private_bootstrap_can_name_a_client(tmp_path):
    identity = {"user_id": "uid:501", "provider": "local", "profile_id": str(tmp_path), "instance_id": "owner",
                "capabilities": frozenset({"session:read"}), "client": CLIENT}
    authority = SimpleNamespace(profile_id=str(tmp_path), instance_id="owner", persistence=None, events={})
    assert AuthorityConnection(authority, object(), {**identity, "native_bootstrap": True}).client == CLIENT
    # A dashboard/browser identity cannot claim it by adding the field.
    assert AuthorityConnection(authority, object(), identity).client is None


def test_groups_send_stamps_the_connections_client_and_a_payload_cannot_choose_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps({"hosted_rooms": {"profiles": {}}}))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        authority = SimpleNamespace(profile_id=str(tmp_path), instance_id="owner", persistence=db, events={})
        identity = {"user_id": "uid:501", "provider": "local", "profile_id": str(tmp_path), "instance_id": "owner",
                    "capabilities": frozenset({"session:read", "session:submit"}), "native_bootstrap": True}
        controller = AuthorityConnection(authority, object(), {**identity, "client": CLIENT})
        desktop = AuthorityConnection(authority, object(), identity)
        sent = []

        class Service:
            store, placement = db, "profile"
            runtime = SimpleNamespace(status=lambda: {"running": True, "stopping": False})

            def authorize_room(self, subject, room_id, **_):
                assert subject == "uid:501"

            def send(self, *, room_id, event_id, payload, client=None):
                sent.append(client)
                return {"room_id": room_id, "seq": len(sent), "event_id": event_id, "kind": "message.user",
                        "actor": {"kind": "user", "id": f"client:{client}" if client else "desktop"},
                        "authority_epoch": 1, "payload": payload, "created_at": 0}

        authority.hosted_room_service = Service()

        async def probe():
            for connection in (controller, desktop):
                reply = await connection.dispatch({"id": 1, "method": "groups.send", "params": {
                    "room_id": "r", "event_id": "e", "payload": {"text": "hi", "thread_id": "t1"}}})
                assert reply["result"]["accepted"], reply
            forged = await controller.dispatch({"id": 2, "method": "groups.send", "params": {
                "room_id": "r", "event_id": "e2", "client": "desktop",
                "payload": {"text": "hi", "thread_id": "t1"}}})
            assert "error" in forged
        asyncio.run(probe())
    assert sent == [CLIENT, None]


def test_a_member_prompt_names_the_controller_from_the_actor_and_desktop_stays_user(store):
    service = HostedRoomService(_server(), store=store, placement="profile")
    service.rpc = _PromptRecordingRPC()
    service.runtime.rpc = service.rpc
    service.local_profiles = lambda: ("default", "ops")
    service.create_room(room_id="room-1", name="Controller room", members=[
        {"member_id": "default", "profile": "default", "handle": "hermes"},
        {"member_id": "ops", "profile": "ops", "handle": "ops"}])
    service.start()
    service.send(room_id="room-1", event_id="c1", payload={"text": "@hermes from the controller", "thread_id": "t1"},
                 client=CLIENT)
    _wait_for(lambda: len(service.rpc.prompts) == 1)
    service.send(room_id="room-1", event_id="d1", payload={"text": "@hermes from desktop", "thread_id": "t1"})
    _wait_for(lambda: len(service.rpc.prompts) == 2)
    assert service.stop(timeout=5.0)

    events = {e["event_id"]: e for e in service._events("room-1") if e["kind"] == "message.user"}
    assert events["c1"]["actor"] == {"kind": "user", "id": f"client:{CLIENT}"}
    assert events["d1"]["actor"] == {"kind": "user", "id": "desktop"}
    first, second = (prompt for _, prompt in service.rpc.prompts)
    assert f"User (client:{CLIENT}): @hermes from the controller" in first
    assert "User (user)" not in first
    assert "User (user): @hermes from desktop" in second


def test_every_member_turn_carries_the_generic_room_contract_in_system_context():
    from types import SimpleNamespace as NS
    from gateway.hosted_room_discussion import MEMBER_ROOM_CONTRACT
    from gateway.platforms.api_server_runs import _member_instructions
    from gateway.session_worker_construct import _ephemeral_prompt

    # General-purpose: names no person or deployment, and states the three rules members need.
    assert "Alex" not in MEMBER_ROOM_CONTRACT and "Kip" not in MEMBER_ROOM_CONTRACT
    assert "`User (client:<label>)` is an external software client or controller" in MEMBER_ROOM_CONTRACT
    assert "grants no additional authority" in MEMBER_ROOM_CONTRACT
    assert "never resolves a tool approval" in MEMBER_ROOM_CONTRACT

    # Peer-dispatched room turns: contract first, caller instructions kept; a plain run is untouched.
    assert _member_instructions(None, {"room_id": "r"}) == MEMBER_ROOM_CONTRACT
    assert _member_instructions("extra", {"room_id": "r"}) == f"{MEMBER_ROOM_CONTRACT}\n\nextra"
    assert _member_instructions("extra", None) == "extra" and _member_instructions(None, None) is None

    # Managed-worker construction: only a bot_room policy gets it.
    runner = NS(_get_system_prompt_for_channel=lambda *_, **__: "profile prompt")
    authority = NS(runner=runner)
    room = NS(source="bot_room", ignore_user_config=False, skills_prompt=None, client_env_scope=lambda: __import__("contextlib").nullcontext())
    assert _ephemeral_prompt(authority, room, "c") == f"{MEMBER_ROOM_CONTRACT}\n\nprofile prompt"
    assert _ephemeral_prompt(authority, NS(**{**vars(room), "source": "gui"}), "c") == "profile prompt"
