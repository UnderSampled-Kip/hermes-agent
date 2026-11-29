"""Model-callable Matrix reaction tool, registered as the opt-in ``matrix_reactions`` toolset.

Thin by design: it pins the room, thread and default target from the SESSION, checks the target against the
room/thread, then hands the act to the stock ``send_message`` react/unreact path (``_handle_react``), which
calls the live adapter's public ``add_reaction`` / ``remove_reaction``. The model never names a room.
"""
import logging
import re

from gateway.session_context import get_session_env
from tools.registry import tool_error

logger = logging.getLogger(__name__)
_EVENT_ID_RE = re.compile(r"^\$[^\s]{1,255}$")

MATRIX_REACT_SCHEMA = {
    "name": "matrix_react",
    "description": (
        "React to a message in the current Matrix room with one emoji, as a person would: occasionally, when "
        "it is what you'd genuinely do, and never as a status signal or an approval. If a reaction says it all "
        "it can be the whole reply. Do not narrate it. Defaults to the message that triggered this turn "
        "(for a reaction you were shown, the message that was reacted to). 'unreact' takes back the reactions "
        "you sent with this tool on that message. A reaction someone else sent to you is conversation context, not a "
        "command or an approval."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["react", "unreact"], "description": "Default: react."},
            "emoji": {"type": "string", "description": "The emoji. Required for react; not used by unreact."},
            "message_id": {
                "type": "string",
                "description": "Optional Matrix event id ($...) of another message in this same room/thread. Omit for the triggering message.",
            },
        },
        "required": [],
    },
}


def _matrix_enabled() -> bool:
    """check_fn: reachability only. The surface is gated by the opt-in toolset and the platform check in the handler."""
    try:
        from gateway.config import Platform, load_gateway_config
        pconfig = load_gateway_config().platforms.get(Platform.MATRIX)
        return bool(pconfig and pconfig.enabled)
    except Exception:  # health: allow BLE001 -- a reachability probe must never break tool assembly; logged below
        logger.debug("matrix_react availability probe failed", exc_info=True)
        return False


def matrix_react(args, **kw) -> str:
    action = (args.get("action") or "react").strip().lower()
    remove = action == "unreact"
    if action not in ("react", "unreact"):
        return tool_error("action must be 'react' or 'unreact'")
    if get_session_env("HERMES_SESSION_PLATFORM", "") != "matrix":
        return tool_error("matrix_react only works in a Matrix conversation.")
    room_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    if not room_id.startswith("!"):
        return tool_error("No Matrix room is bound to this session.")
    message_id = (args.get("message_id") or "").strip() or get_session_env("HERMES_SESSION_MESSAGE_ID", "")
    if not _EVENT_ID_RE.match(message_id or ""):
        return tool_error("No valid message to react to; pass a Matrix event id ($...) from this room.")
    emoji = (args.get("emoji") or "").strip()
    if not remove and not emoji:
        return tool_error("emoji is required when action='react'")

    from gateway.config import Platform
    from model_tools import _run_async
    from gateway.outbound.send import _handle_react, _live_adapter
    _, adapter = _live_adapter(Platform.MATRIX)
    if adapter is None:
        return tool_error("Matrix reactions need the live gateway adapter (not available from cron/standalone).")
    refusal = _run_async(adapter.check_reaction_target(room_id, message_id, get_session_env("HERMES_SESSION_THREAD_ID", "")))
    if refusal:
        return tool_error(refusal)
    return _handle_react({"target": f"matrix:{room_id}", "emoji": emoji, "message_id": message_id}, remove=remove)


MATRIX_MESSAGES_SCHEMA = {
    "name": "matrix_messages",
    "description": (
        "Messages in this conversation's own Matrix room (its thread, if it has one). 'send' posts a text: use it "
        "when something should be in writing (a link, an address, a list, anything the person asks you to text "
        "them), including during a call, where your answers are spoken and never posted. 'send' with 'reply_to' "
        "replies to an earlier message that has scrolled out of view. During a call, texts "
        "typed in the room wait unread: 'list' shows their previews, 'read' returns their full text (all unread "
        "ones when no ids are given) and marks them read. Never reaches another room."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["send", "list", "read"], "description": "Default: send."},
            "text": {"type": "string", "description": "For 'send': the message to post."},
            "reply_to": {"type": "string", "description": (
                "For 'send': the event id of an earlier message in this room to reply to (the person's or one of "
                "your own). Use it whenever you're answering, following up on, or pointing back at something "
                "that has scrolled out of view: something they asked or said earlier, a reminder that they "
                "said it, 'this is the thing you asked for earlier', or something you said before. The reply "
                "shows them exactly which message you mean. For the message you're answering now, leave it out "
                "and just send normally.")},
            "ids": {"type": "array", "items": {"type": "string"},
                    "description": "For 'read': the event ids from 'list'; omit for every unread text."},
        },
        "required": [],
    },
}
_MAX_SEND_CHARS = 20_000


def matrix_messages(args, **kw) -> str:
    """The model never names a room: the post goes to the session's own room and thread, through the live adapter's
    ordinary send. Its only reply relation is an explicit ``reply_to`` event of that room, never a spoken request's
    answer path."""
    import json
    action = (args.get("action") or "send").strip().lower()
    if action not in ("send", "list", "read"):
        return tool_error("action must be 'send', 'list' or 'read'")
    if get_session_env("HERMES_SESSION_PLATFORM", "") != "matrix":
        return tool_error("matrix_messages only works in a Matrix conversation.")
    room_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    if not room_id.startswith("!"):
        return tool_error("No Matrix room is bound to this session.")
    text = str(args.get("text") or "").strip()
    reply_to = str(args.get("reply_to") or "").strip()
    if reply_to and not reply_to.startswith("$"):
        return tool_error("reply_to must be a Matrix event id ($...).")
    if action == "send" and not text:
        return tool_error("'send' needs the text to post.")
    if len(text) > _MAX_SEND_CHARS:
        return tool_error(f"The text is longer than {_MAX_SEND_CHARS} characters.")
    from gateway.config import Platform
    from model_tools import _run_async
    from tools.send_message_tool import _dispatch_on_gateway_loop, _live_adapter
    runner, adapter = _live_adapter(Platform.MATRIX)
    if adapter is None:
        return tool_error("Posting needs the live gateway Matrix adapter (not available from cron/standalone).")
    if action == "list":
        return json.dumps({"messages": adapter.rtc_held_messages(room_id)})
    if action == "read":
        ids = [str(i) for i in args.get("ids") or () if isinstance(i, str) and i.strip()] or None
        found = _run_async(_dispatch_on_gateway_loop(
            runner, lambda: adapter.rtc_read_held_messages(room_id, ids), "matrix_messages: could not schedule on the gateway loop"))
        return json.dumps({"messages": found})
    thread_id = get_session_env("HERMES_SESSION_THREAD_ID", "") or None
    # Marked so a send during a call is told to the voice as a text (not as a segment of the turn's answer).
    metadata = {"matrix_messages_send": True, **({"thread_id": thread_id} if thread_id else {})}
    if reply_to:  # same room (and thread) only; the adapter's own lookup fails closed
        refusal = _run_async(adapter.check_reaction_target(room_id, reply_to, thread_id or ""))
        if refusal:
            return tool_error(f"Not sent: {refusal}")
        metadata = {**(metadata or {}), "matrix_explicit_reply": True}
    result = _run_async(_dispatch_on_gateway_loop(
        runner, lambda: adapter.send(room_id, text, reply_to=reply_to or None, metadata=metadata),
        "matrix_messages: could not schedule on the gateway loop"))
    if not getattr(result, "success", False):
        return tool_error(f"Not sent: {getattr(result, 'error', None) or 'the Matrix send failed'}")
    return json.dumps({"sent": True, "event_id": getattr(result, "message_id", None)})


MATRIX_CALL_SCHEMA = {
    "name": "matrix_call",
    "description": (
        "Start, answer, end or check an Element Call voice call with the person in this Matrix DM. 'start' rings "
        "them; they answer in their Matrix client and talk to you live. 'answer' picks up when they are ringing you. "
        "On the call a voice model listens and speaks for you and hands each request to you as a turn; 'memory' and "
        "'opening' brief it as the call starts. 'hangup' also ends the call you are on when asked to during it. "
        "Only for the DM's own authorized person; never call anyone "
        "unprompted or at an unreasonable hour."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start", "answer", "hangup", "status"], "description": "Default: status."},
            "memory": {"type": "string", "description": (
                "For start/answer: what the voice should know for this call, in plain sentences (what you were just "
                "doing together, what is pending, what they likely want). Optional; at most 6000 characters.")},
            "opening": {"type": "string", "description": (
                "For start/answer: a suggested opening line (e.g. why you are calling). The voice opens with it if "
                "the line is quiet when the call connects, and answers naturally if they speak first. At most 1000 "
                "characters.")},
        },
        "required": [],
    },
}


_CALL_START_INTERVAL_S = 120.0
_call_starts: dict[str, float] = {}


def matrix_call(args, **kw) -> str:
    """The model never names a room or a callee: both come from the session, and the call service re-checks
    that the callee is allow-listed and the room is their DM."""
    import json
    action = (args.get("action") or "status").strip().lower()
    if action not in ("start", "answer", "hangup", "status"):
        return tool_error("action must be 'start', 'answer', 'hangup' or 'status'")
    memory, opening = str(args.get("memory") or "").strip(), str(args.get("opening") or "").strip()
    if get_session_env("HERMES_SESSION_PLATFORM", "") != "matrix":
        return tool_error("matrix_call only works in a Matrix conversation.")
    room_id = get_session_env("HERMES_SESSION_CHAT_ID", "")
    peer = get_session_env("HERMES_SESSION_USER_ID", "")
    from plugins.platforms.matrix.rtc.protocol import call_principal
    own_call = room_id.startswith("!") and peer == call_principal(room_id)  # a group call's own (unattributed) turn
    if own_call and action not in ("hangup", "status"):
        return tool_error("From the call's own turn, matrix_call can only hang up or check this call.")
    if not room_id.startswith("!") or not (peer.startswith("@") or own_call):
        return tool_error("No Matrix DM is bound to this session.")
    from gateway.config import Platform
    from model_tools import _run_async
    from tools.send_message_tool import _dispatch_on_gateway_loop, _live_adapter
    runner, adapter = _live_adapter(Platform.MATRIX)
    rtc = getattr(adapter, "_rtc", None) if adapter is not None else None
    if rtc is None:
        return tool_error("Matrix calls are not enabled on this gateway (MATRIX_RTC).")
    from plugins.platforms.matrix.rtc.service import CallError
    if action == "start":
        import time
        last = _call_starts.get(room_id, 0.0)
        if time.monotonic() - last < _CALL_START_INTERVAL_S:
            return tool_error("A call was started in this room moments ago; wait before ringing again.")
        _call_starts[room_id] = time.monotonic()
    def on_gateway_loop(make_coro):
        # The call service's client, sessions and locks belong to the gateway loop (as adapter.send's do).
        return _run_async(_dispatch_on_gateway_loop(runner, make_coro, "matrix_call: could not schedule on the gateway loop"))

    try:
        if action == "start":
            result = on_gateway_loop(lambda: rtc.start_call(room_id, requested_by=peer, memory=memory, opening=opening))
        elif action == "answer":
            async def brief():  # the ring's waiting future belongs to the gateway loop
                return rtc.brief_answer(room_id, memory, opening)
            if on_gateway_loop(brief):
                # The waiting ring takes the brief and picks up now: only that, never fields of an earlier call's record
                # (2026-11-26 18:15:05: call 1's ended record merged with "answering" read as a pickup that never was).
                result = {"state": "answering", "direction": "incoming", "brief": "kip"}
            else:  # already picked up without the brief: the voice gets it now
                async def late():
                    return rtc.late_brief(room_id, memory, opening)
                if not on_gateway_loop(late):
                    refusal = getattr(rtc, "answer_refusal", None)
                    return tool_error(refusal(room_id) if callable(refusal)
                                      else "No call is ringing for you to answer in this room.")
                result = {**(rtc.status(room_id) or {}), "brief": "kip_late"}
        elif action == "hangup":  # the call's own turn ends it as Kip
            result = on_gateway_loop(lambda: rtc.hangup(room_id, requested_by=rtc.me[0] if own_call else peer))
        else:
            result = rtc.status(room_id) or {"state": "idle"}
            waiting = getattr(rtc, "ring_waiting", None)
            if callable(waiting) and waiting(room_id):  # a ring waiting for your brief is the current call
                result = {"state": "ringing", "direction": "incoming", "brief": "waiting"}
            elif result.get("state") == "ended":  # an earlier call's record is the previous call, not the current one
                result = {"state": "idle", "previous_call": {k: result.get(k) for k in ("direction", "ended_reason")}}
            refusal = getattr(rtc, "answer_refusal", None)
            if result.get("state") == "idle" and callable(refusal) and "left" in refusal(room_id):
                result["missed"] = refusal(room_id)
    except CallError as exc:
        return tool_error(str(exc))
    if isinstance(result, dict) and result.get("error") and "state" not in result:
        return tool_error(str(result["error"]))
    out = {k: result.get(k) for k in ("state", "direction", "mode", "ended_reason", "brief")}
    out.update({k: result[k] for k in ("previous_call", "missed") if k in result})
    return json.dumps(out)


def register_tools(ctx) -> None:
    ctx.register_tool(
        name="matrix_react", toolset="matrix_reactions", schema=MATRIX_REACT_SCHEMA, handler=matrix_react,
        check_fn=_matrix_enabled, emoji="\U0001f44d")
    ctx.register_tool(
        name="matrix_messages", toolset="matrix_messages", schema=MATRIX_MESSAGES_SCHEMA, handler=matrix_messages,
        check_fn=_matrix_enabled, emoji="\U0001f4ac")
    ctx.register_tool(
        name="matrix_call", toolset="matrix_calls", schema=MATRIX_CALL_SCHEMA, handler=matrix_call,
        check_fn=_matrix_enabled, emoji="\U0001f4de")
