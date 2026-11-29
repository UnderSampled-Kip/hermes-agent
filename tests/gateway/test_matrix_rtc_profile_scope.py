"""An incoming call opens its voice inside the room's profile scope.

Live, 2026-11-25 14:33:21 on the multiplexed gateway: Kip's outbound calls opened Phonic (the call ran from his
matrix_call turn, which carried its profile's secret scope), but an incoming call, answered from the Matrix sync loop
with no turn on the stack, could not read PHONIC_API_KEY ("an internal profile-scoping bug on the multiplexed
gateway") and ended "voice session not opened". The adapter now binds the room's profile scope for the call's voice,
as gateway/AGENTS.md asks for any profile activity outside a turn.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tests.gateway.test_matrix_rtc_call_room import ROOM, _matrix_adapter
from tests.gateway.test_matrix_rtc import PEER


class _Voice:
    """A backend that, like Phonic, reads a profile secret when it opens."""
    MEDIA = "pcm"

    def __init__(self):
        self.key = None

    async def open(self, instructions, memory="", opening="", offer_sdp="", welcome=False, resume=None):
        from agent.secret_scope import get_secret_str
        self.key = get_secret_str("FX_PROFILE_ONLY_KEY")
        return ""

    async def events(self):
        await asyncio.sleep(3600)
        yield {}

    async def close(self):
        pass


def _service(host):
    from plugins.platforms.matrix.rtc.service import Call, MatrixRTCService, RTCConfig
    svc = MatrixRTCService(host, RTCConfig(enabled=True))
    voice = _Voice()
    svc._direct_factory = lambda: voice
    call = svc.calls[ROOM] = Call(room_id=ROOM, controller=PEER, direction="incoming", state="active", voice="on")
    call.consumer = SimpleNamespace()
    answers = []

    async def send_consumer(c, message):
        answers.append(message)
    svc._send_consumer = send_consumer
    return svc, call, voice, answers


@pytest.fixture
def multiplexed(tmp_path):
    from agent.secret_scope import reset_multiplex_context, set_multiplex_context
    home = tmp_path / "profile-home"
    home.mkdir()
    (home / ".env").write_text("FX_PROFILE_ONLY_KEY=profile-value\n")
    token = set_multiplex_context(True)
    yield home
    reset_multiplex_context(token)


@pytest.mark.asyncio
async def test_without_the_rooms_scope_an_answered_call_cannot_read_its_profile_secret(multiplexed):
    svc, call, voice, answers = _service(SimpleNamespace())  # a host that binds nothing: the live failure
    await svc._direct_open(call, call.consumer, "")
    assert answers == [{"type": "answer", "error": "voice session not opened"}] and voice.key is None


@pytest.mark.asyncio
async def test_an_answered_call_opens_its_voice_in_the_rooms_profile_scope(multiplexed):
    adapter, _receipts, _turns = _matrix_adapter()
    resolved = []

    def key_for(source):
        resolved.append(source.chat_id)
        return multiplexed
    adapter.gateway_runner = SimpleNamespace(_profile_scope_key_for_source=key_for)
    svc, call, voice, answers = _service(adapter)
    await svc._direct_open(call, call.consumer, "")
    assert answers == [{"type": "answer", "sdp": ""}] and voice.key == "profile-value"
    assert resolved == [ROOM]  # the room's own profile, resolved the way a turn's would be
    for task in call.tasks:
        task.cancel()
