"""A real gateway session authority with one running claim standing in for a native runtime's launching turn, wired
through ``TurnRunner._wire_turn_agent_callbacks`` (the host's per-turn delivery and background-lease offer). Shared by
the Codex native-background tests and runtime plugins' suites."""
import asyncio
import time
import types

from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef
from hermes_state import SessionDB
from hermes_state_runtime import admit_session_input, begin_runtime_epoch, claim_session_input, settle_session_input


class Gateway:
    """An idle LOCAL session in a real authority, with one running claim that stands in for the parent turn."""

    def __init__(self, tmp_path):
        self.db = SessionDB(tmp_path / "lease.db")
        self.db.create_session("s", source="local")
        self.epoch = begin_runtime_epoch(self.db, instance_id="lease")
        self.authority = SessionAuthority(types.SimpleNamespace(_draining=False), profile_id="p",
                                          instance_id="lease", db=self.db, epoch=self.epoch)
        self.live = self.authority.sessions["s"] = LiveSession(None, "route")
        self.other = self.authority.sessions["other"] = LiveSession(None, "other-route")
        self.ref = SessionRef("p", "s")
        self.actor = SessionActor("operator", "p", frozenset({"session:read", "session:approve", "session:control"}), "viewer")
        admit_session_input(self.db, epoch=self.epoch, principal_id="operator", session_id="s",
                            request_id="parent", payload={"text": "launch"})
        self.claim = claim_session_input(self.db, epoch=self.epoch, session_id="s")

    def wire(self, agent):
        ctx = types.SimpleNamespace(
            progress_callback=None, native_tool_start_callback=None, voice_ack_callback=None, _voice_ack_guild=[None],
            voice_turn=False, _native_slack_task_cards=False, native_tool_complete_callback=None,
            _step_callback_sync=None, _hooks_ref=types.SimpleNamespace(loaded_hooks=[]), _status_callback_sync=None,
            _event_callback_sync=None, _status_adapter=None, session_key="route", user_config={},
            source=types.SimpleNamespace(platform=Platform.LOCAL), mute_notification_reply=False,
            _thinking_enabled=False, agent_holder=[None], tools_holder=[None], process_task_id=None,
            process_baseline=None, run_generation=self.claim["generation"])
        holder = types.SimpleNamespace(
            _ctx=ctx, _approval_owner=(self.authority, "s", self.claim["generation"]),
            _runner=types.SimpleNamespace(_service_tier=None, _consume_pending_turn_sidecar_notes=lambda _k: []),
            _make_bg_review_callbacks=lambda: (lambda _m: None, lambda: None),
            combined_tool_start_callback=lambda *a, **k: None, combined_tool_complete_callback=lambda *a, **k: None,
            _merge_turn_request_overrides=TurnRunner._merge_turn_request_overrides,
            _clarify_callback_sync=lambda *a, **k: None, _notice_callback_sync=lambda *a, **k: None,
            _local_notice_callback_sync=lambda *a, **k: None, _local_notice_clear_callback_sync=lambda *a, **k: None,
            _attach_session_title_callback=lambda _a, _c: None)
        TurnRunner._wire_turn_agent_callbacks(holder, agent, {}, None, None, None, False)

    def settle_parent(self):
        settle_session_input(self.db, epoch=self.epoch, admission_id=self.claim["admission_id"],
                             generation=self.claim["generation"], outcome="completed")

    async def prompt(self, count=1, timeout=5):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            prompts = (await self.authority.attach(self.actor, self.ref)).prompts
            if len(prompts) >= count:
                return prompts[-1]
            await asyncio.sleep(0.02)  # health: allow HX013 -- the condition is an async read
        raise AssertionError("no approval prompt was published for the worker")
