"""The host approval surface native runtimes (Codex app-server, Claude Code) answer permission asks through."""


def resolve_approval_callback():
    """The host approval surface for a native runtime's permission asks, or None (fail closed).

    Same host APIs ordinary Hermes tools use: the callback an attended CLI registered, else the gateway notifier
    registered for this session (``tools.approval._gateway_notify_cb``) in an attended gateway turn or an
    api_server turn whose notifier a client can answer (``/v1/runs``, streaming chat: the gate ``_presence``
    applies to ordinary tools). Cron, ``-q``, plain API calls with no notifier and other unattended contexts, or a
    gateway turn with no notifier, get None and the ask is denied."""
    from tools.approval_context import _no_user_can_answer, _is_gateway_approval_context, get_current_approval_route
    from tools.terminal_tool import _get_approval_callback
    from tools.approval import _gateway_notify_cb, unattended_notifier_answers
    answerable_run = unattended_notifier_answers()
    if _no_user_can_answer() and not answerable_run:
        return None
    callback = _get_approval_callback()
    gateway_answers = ((_is_gateway_approval_context() or answerable_run)
                       and _gateway_notify_cb(get_current_approval_route()) is not None)
    # A delegated child's worker carries a placeholder deny callback only so a prompt can't fall back to input();
    # with an answerable gateway session it must not shadow the human (an explicit auto-approve opt-in still wins).
    if callback is not None and not (gateway_answers and getattr(callback, "defers_to_gateway", False)):
        return callback
    return gateway_approval_prompt if gateway_answers else None


def gateway_approval_prompt(command, description, *, allow_permanent=False):
    """Blocking gateway round-trip through the same ``_await_gateway_decision`` the terminal guard uses.

    Returns the user's choice, ``"deny"``/``"timeout"`` per the host's answer, or ``"unavailable"`` when the
    prompt was cancelled or could not be delivered. A one-operation prompt: never offers session/permanent scope."""
    from agent.redact import redact_sensitive_text
    from tools.approval_context import get_current_approval_route
    from tools.approval import _gateway_notify_cb, _await_gateway_decision
    key = get_current_approval_route()
    notify = _gateway_notify_cb(key)
    if notify is None:
        return "unavailable"
    data = {"command": redact_sensitive_text(command, force=True),
            "description": redact_sensitive_text(description, force=True),
            "pattern_key": "native_runtime_permission", "pattern_keys": ["native_runtime_permission"],
            "allow_permanent": False, "allow_session": False}
    decision = _await_gateway_decision(key, notify, data, surface="gateway")
    if decision.get("cancelled") or decision.get("notify_failed"):
        return "unavailable"
    if not decision.get("resolved"):
        return "timeout"
    choice = decision.get("choice") or "deny"
    # The prompt hides its session/permanent buttons, but a typed `/approve session|always` still reaches the queue
    # and the Codex exec/patch wire maps it to acceptForSession: cut it to this one operation here, not in the shared queue.
    return "once" if choice in ("session", "always") else choice
