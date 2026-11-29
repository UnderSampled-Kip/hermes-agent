"""The displayed trigger and cached agent must follow the selected auto-compactor."""
from types import SimpleNamespace

from agent.auto_compaction import resolve_policy
from gateway.slash_commands_status import _context_compressor_lines


def test_off_disables_session_hygiene():
    from gateway.run_turn_hygiene import GatewayTurnHygieneMixin
    settings = SimpleNamespace(model="", compression_enabled=True)
    # No numeric hygiene knobs are present, so the config reader needs only its existing defaults.
    for key in ("hard_msg_limit", "timeout_seconds", "total_ceiling_seconds",
                "max_turn_hold_seconds", "failure_cooldown_seconds"):
        setattr(settings, key, 10)
    GatewayTurnHygieneMixin._hmwa_hygiene_read_config(settings, {"compression": {"auto": "off"}})
    assert not settings.compression_enabled
