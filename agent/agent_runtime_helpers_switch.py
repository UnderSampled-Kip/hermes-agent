"""Post-switch bookkeeping for ``switch_model`` (billing route, left native runtime session)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _persist_switch_billing_route(agent) -> None:
    """Persist the billing route so dashboard Model cards show the post-switch provider."""
    # _session_db / session_id may be unset (tests, bare agents).
    session_db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None)
    if session_db is None or not session_id:
        return
    try:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        (store.usage.set_billing_route if store is not None else session_db.update_session_billing_route)(
            session_id, provider=agent.provider, base_url=agent.base_url, billing_mode=getattr(agent, "api_mode", None),
        )
    except Exception:
        logger.warning("Failed to persist billing route after model switch", exc_info=True)


def _retire_stale_runtime_sessions(agent, old_api_mode) -> None:
    """After a successful switch, close the adapter session of a native runtime the agent just LEFT. Codex keeps its
    stored thread binding and Claude its durable session id, so switching back resumes them; a same-runtime switch
    keeps its session (the adapters rebuild only when prompt/model/provider/tools change)."""
    new_api_mode = getattr(agent, "api_mode", None)
    if old_api_mode == new_api_mode:
        return
    from agent.agent_runtime import get_runtime_for_agent
    runtime = get_runtime_for_agent(agent, old_api_mode)
    if runtime is not None and runtime.api_mode:
        runtime.close_session(agent)
        if getattr(agent, "_agent_runtime_ref", None) is runtime:
            delattr(agent, "_agent_runtime_ref")
