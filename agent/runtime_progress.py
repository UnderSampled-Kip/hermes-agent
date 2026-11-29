"""The common, runtime-independent progress publisher of an ``AgentRuntime`` turn.

The host hands every external runtime a ``RuntimeProgress`` as ``progress=`` in ``run_turn``. A runtime calls it while
it works, BEFORE its final: ``text`` (streamed delta), ``reasoning`` (a streamed reasoning/summary delta the runtime
exposes as such), ``interim`` (a finished intermediate message), ``tool_started`` / ``tool_completed`` and ``alive``.
Each call lands on the display callbacks every host surface already attaches to the agent for ordinary Hermes (stream
delta, reasoning delta, interim, tool progress and tool-card callbacks); there is no separate display channel; the
reasoning sink applies the surface's own reasoning-display settings. ``take_streamed`` hands back (and clears) the text
streamed since the last message boundary, for the interim/final de-dup. Progress is display only: it is never added to
``messages`` or ``final_response``, which the runtime returns exactly and which settle separately. How native events
map onto these calls stays adapter-specific.

Tool lifecycle is also host activity state, whatever sinks are wired: the native calls started and not yet completed
in this turn are the agent's ``current_tool`` (``native_current_tool``) for the gateway and delegation stale monitors,
so a quiet native tool gets the same busy-tool ceiling as a Hermes one. Calls are tracked by id, so overlapping calls,
duplicate or unmatched completions never end another call's busy state. What the tool sinks see is display-safe
(``native_display_args``, and a string preview force-redacted); the runtime's own record of the call stays raw.

Lifetime: a publisher is bound to the callbacks wired when the host created it, and the host ends it (``close()``) when
``run_turn`` settles, even on error, so a retained handle can never stream into a later turn, and the calls it still
had open end with it.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Native shell tools (Codex ``exec_command``, Claude Code ``Bash``): their command text gets the terminal tool's forced
# display redaction.
_NATIVE_SHELL_TOOLS = frozenset({"exec_command", "Bash"})


def native_display_args(name: str, args: Optional[dict]) -> Optional[dict]:
    """Display-safe copy of a native tool call's args for progress previews and tool cards; the executed args stay raw.

    Native shell command text is force-redacted as the terminal tool's display path does; Hermes tools reached through
    the hermes-tools MCP server carry the bare Hermes tool name, so the shared display redactor applies."""
    if not isinstance(args, dict):
        return args
    if name in _NATIVE_SHELL_TOOLS and isinstance(args.get("command"), str):
        from agent.redact import redact_sensitive_text
        return {**args, "command": redact_sensitive_text(args["command"], force=True)}
    from agent.display import redact_tool_args_for_display
    return redact_tool_args_for_display(name, args) or args


_FOREGROUND = ("_fire_stream_delta", "_fire_reasoning_delta", "_emit_interim_assistant_message", "tool_progress_callback",
               "tool_start_callback", "tool_complete_callback", "_touch_activity")


class RuntimeProgress:
    """Belongs to ONE turn: its sinks are the ones wired when the host created it, never whatever the (cached, re-wired)
    agent holds later, and it ends with ``close()`` at ``run_turn`` settlement (return, error or interrupt)."""

    def __init__(self, agent: Any, runtime: str) -> None:
        self.agent, self.runtime = agent, runtime
        self._sinks = {name: getattr(agent, name, None) for name in _FOREGROUND}
        self._closed = False
        self._open_tools: dict[str, str] = {}  # call id -> name, in start order (the reader thread writes it)
        self._tools_lock = threading.Lock()
        agent._native_turn_progress = self

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def current_tool(self) -> Optional[str]:
        """The native calls running now, named as the host names concurrent tools; None when none (or closed)."""
        with self._tools_lock:
            return ", ".join(self._open_tools.values()) or None

    def close(self) -> None:
        """The launching turn settled: every later call is a no-op (idempotent)."""
        with self._tools_lock:
            self._closed = True
            self._open_tools.clear()
        if getattr(self.agent, "_native_turn_progress", None) is self:
            self.agent._native_turn_progress = None

    def _call(self, name: str, *args: Any, **kwargs: Any) -> None:
        fn = self._sinks.get(name)
        if fn is None or self._closed:
            return
        try:
            fn(*args, **kwargs)
        except Exception:
            logger.debug("%s raised publishing runtime progress", name, exc_info=True)

    def text(self, delta: str) -> None:
        if delta:
            self._call("_fire_stream_delta", delta)

    def reasoning(self, delta: str) -> None:
        if delta:
            self._call("_fire_reasoning_delta", delta)

    def take_streamed(self) -> str:
        """The assistant text streamed since the last message boundary, cleared (a new message starts empty)."""
        if self._closed:
            return ""
        streamed = getattr(self.agent, "_current_streamed_assistant_text", "") or ""
        self.agent._current_streamed_assistant_text = ""
        return streamed

    def interim(self, text: str, *, streamed: str = "") -> None:
        """A finished intermediate assistant message (commentary); hidden when the user turned commentary off."""
        if self._closed or not text or not getattr(self.agent, "show_commentary", True):
            return
        self.agent._current_streamed_assistant_text = streamed  # the gateway's already-streamed check compares it
        self._call("_emit_interim_assistant_message", {"role": "assistant", "content": text})

    def tool_started(self, call_id: str, name: str, args: Optional[dict] = None, *, preview: Any = None) -> None:
        args = native_display_args(name, args if args is not None else {})
        if isinstance(preview, str):
            from agent.redact import redact_sensitive_text
            preview = redact_sensitive_text(preview, force=True)
        with self._tools_lock:
            if not self._closed:
                self._open_tools[call_id] = name
        self._call("tool_progress_callback", "tool.started", name, preview, args)
        self._call("tool_start_callback", call_id, name, args)

    def tool_completed(self, call_id: str, name: str, args: Optional[dict] = None, *, result: Any = None,
                       is_error: bool = False, duration: Optional[float] = None) -> None:
        args = native_display_args(name, args if args is not None else {})
        with self._tools_lock:
            self._open_tools.pop(call_id, None)
        self._call("tool_progress_callback", "tool.completed", name, None, None,
                   duration=duration, is_error=is_error, result=result)
        self._call("tool_complete_callback", call_id, name, args, result)

    def alive(self, what: str) -> None:
        """The runtime is making progress (refreshes the activity clock without display)."""
        self._call("_touch_activity", what)


def native_current_tool(agent: Any) -> Optional[str]:
    """The native tools running in ``agent``'s external turn now (see ``RuntimeProgress.current_tool``)."""
    progress = getattr(agent, "_native_turn_progress", None)
    return progress.current_tool if progress is not None else None
