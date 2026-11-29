"""Focused helpers used by live model/runtime switches."""

from __future__ import annotations


def _apply_switched_provider_request_overrides(agent, new_provider):
    """Re-derive switched-to request overrides, retaining unrelated override fields."""
    from agent.agent_init import _custom_provider_extra_body_for_agent

    # Prefer the init-time cache (agent._custom_providers); reload only if absent.
    custom_providers = getattr(agent, "_custom_providers", None)
    if custom_providers is None:
        try:
            from hermes_cli.config import load_config, get_compatible_custom_providers

            custom_providers = get_compatible_custom_providers(load_config())
        except Exception:
            custom_providers = []
    new_extra_body = _custom_provider_extra_body_for_agent(
        provider=new_provider,
        model=getattr(agent, "model", "") or "",
        base_url=getattr(agent, "base_url", "") or "",
        custom_providers=custom_providers or [],
    )
    overrides = dict(getattr(agent, "request_overrides", {}) or {})
    overrides.pop("extra_body", None)  # always drop the previous provider's extra_body
    if new_extra_body:
        overrides["extra_body"] = dict(new_extra_body)
    agent.request_overrides = overrides
