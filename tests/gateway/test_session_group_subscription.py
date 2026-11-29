"""``groups.subscribe`` pushes committed room events over a real gateway process and websocket."""
import asyncio
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, websocket


async def rpc(ws, method, *, seen=None, **params):
    """Like the fixture's rpc, but pushed groups.* frames that arrive before the reply are kept."""
    await ws.send(json.dumps({'jsonrpc': '2.0', 'id': method, 'method': method, 'params': params}))
    async with asyncio.timeout(20):
        while True:
            reply = json.loads(await ws.recv())
            if reply.get('id') == method:
                return reply
            if seen is not None and str((reply.get('params') or {}).get('type', '')).startswith('groups.'):
                seen.append(reply)


async def recv_until(ws, stop, seen):
    """Collect pushed groups.* frames until ``stop(frames)``; ordinary replies are ignored."""
    async with asyncio.timeout(60):
        while not stop(seen):
            frame = json.loads(await ws.recv())
            params = frame.get('params') or {}
            if frame.get('method') == 'event' and str(params.get('type', '')).startswith('groups.'):
                seen.append(frame)
    return seen


def test_subscription_pushes_every_committed_event_in_order_and_replays(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / 'profiles' / 'helper').mkdir(parents=True)
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    threading.Thread(target=model.serve_forever, daemon=True).start()
    cfg = {'gateway': {'multiplex_profiles': False},
           'hosted_rooms': {'profiles': {'helper': str(home / 'profiles' / 'helper')}},
           'model': {'provider': 'custom', 'default': 'fixture', 'base_url': f'http://127.0.0.1:{model.server_port}/v1'},
           'auxiliary': {'title_generation': {'enabled': False}}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'profiles' / 'helper' / 'config.yaml').write_text(json.dumps(cfg))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
                             PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    members = [{'member_id': 'one', 'profile': 'default', 'handle': 'one'},
               {'member_id': 'two', 'profile': 'helper', 'handle': 'two'}]

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'groups.create', room_id='room-sub', name='Sub', members=members)
            assert 'result' in created, created
            subscribed = await rpc(ws, 'groups.subscribe', room_id='room-sub', since_seq=0)
            assert subscribed['result']['subscribed'] and subscribed['result']['cursor'] >= 0, subscribed
            replay_cursor = subscribed['result']['cursor']
            seen = []
            sent = await rpc(ws, 'groups.send', seen=seen, room_id='room-sub', event_id='sub-1',
                             payload={'thread_id': 't1', 'text': 'hello everyone'})
            assert sent['result']['accepted'], sent
            await recv_until(ws, lambda frames: any(
                f['params']['payload']['event']['kind'] == 'room.activity'
                for f in frames if f['params']['type'] == 'groups.event'), seen)
            events = [f['params']['payload']['event'] for f in seen if f['params']['type'] == 'groups.event']
            kinds = [e['kind'] for e in events]
            assert kinds[0] == 'message.user' and 'message.member' in kinds and 'turn.settled' in kinds, kinds
            seqs = [e['seq'] for e in events]
            assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs) and seqs[0] == replay_cursor + 1, seqs
            # What was pushed is exactly what the durable log holds (commit publication, not a shadow copy).
            log = (await rpc(ws, 'groups.log', seen=seen, room_id='room-sub', since_seq=replay_cursor))['result']['events']
            assert [e['seq'] for e in log] == seqs and [e['event_id'] for e in log] == [e['event_id'] for e in events]
            # Idempotent resend publishes nothing new.
            await rpc(ws, 'groups.send', room_id='room-sub', event_id='sub-1',
                      payload={'thread_id': 't1', 'text': 'hello everyone'})
            # Replay from a cursor returns the missed events.
            again = await rpc(ws, 'groups.subscribe', room_id='room-sub', since_seq=seqs[0])
            assert [e['seq'] for e in again['result']['events']] == seqs[1:], again
            gone = await rpc(ws, 'groups.unsubscribe', room_id='room-sub')
            assert gone['result']['unsubscribed'], gone
            # Unknown room and foreign profile are refused like every other room method.
            denied = await rpc(ws, 'groups.subscribe', room_id='no-such-room')
            assert 'error' in denied, denied
            wrong = await rpc(ws, 'groups.subscribe', profile='foreign', room_id='room-sub')
            assert wrong['error']['message'] == 'profile_mismatch', wrong
            await rpc(ws, 'groups.disband', room_id='room-sub')

    with daemon(root, home, env, barrier=False) as (_, desc):
        asyncio.run(probe(desc))


class _Wire:
    """A connection transport that records every frame written to it."""

    def __init__(self):
        self.frames = []

    def write(self, obj):
        self.frames.append(obj)
        return True

    def close(self):
        pass


def test_pending_approvals_are_snapshotted_then_pushed_and_scoped_to_the_room(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gateway import hosted_rooms, session_group_controls as controls
    from tests.waiting import wait_until

    class Service:
        # The v0.23.4 service names its records by store + placement (gateway.hosted_rooms.store_key).
        store = SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path))
        placement = 'profile'

        def __init__(self):
            self.listeners = []
            self.pending = [{'kind': 'approval', 'member_id': 'one', 'request_id': 'r1'},
                            {'kind': 'retry', 'task_id': 't'}]

        def authorize_room(self, subject, room_id):
            return None

        def add_pending_listener(self, listener):
            self.listeners.append(listener)

        def status(self, room_id):
            return {'pending_actions': list(self.pending)}

    monkeypatch.setattr(hosted_rooms, 'read_events', lambda *a, **k: {
        'events': [], 'cursor': 0, 'has_more': False, 'latest_seq': 0, 'authority': {'gateway_id': 'g', 'epoch': 1}})
    service, wire = Service(), _Wire()
    connection = SimpleNamespace(transport=wire)
    authority = SimpleNamespace(hosted_room_service=service)
    actor = SimpleNamespace(subject='s')

    def pending_frames():
        return [f for f in wire.frames if f['params']['type'] == 'groups.pending_action']

    def wait_for(count):
        return wait_until(lambda: len(pending_frames()) >= count and pending_frames(), what=f"{count} pending frames")

    try:
        first = controls._subscription(connection, authority, actor, 'groups.subscribe', {'room_id': 'room-a'})
        assert [a['request_id'] for a in first['pending_actions']] == ['r1']  # approvals only
        controls._subscription(connection, authority, actor, 'groups.subscribe', {'room_id': 'room-a'})
        assert len(service.listeners) == 1  # one service listener however many subscribes
        action = {'kind': 'approval', 'member_id': 'two', 'request_id': 'r2'}
        service.listeners[0]('room-a', 'two', action)
        service.listeners[0]('room-b', 'two', action)  # another room: not delivered
        got = wait_for(1)
        assert len(got) == 1 and got[0]['params']['payload'] == {'room_id': 'room-a', 'member_id': 'two', 'action': action}
        service.listeners[0]('room-a', 'two', None)
        assert wait_for(2)[1]['params']['payload']['action'] is None
        controls._subscription(connection, authority, actor, 'groups.unsubscribe', {'room_id': 'room-a'})
        assert not [key for key in controls._SUBSCRIPTIONS if key[0] == id(connection)]  # nothing left to deliver to
    finally:
        controls.release_room_subscriptions(connection)
