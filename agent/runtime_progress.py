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

Lifetime: a publisher is bound to the callbacks wired when the host created it, and the host ends it (``close()``) when
``run_turn`` settles, even on error, so a retained handle can never stream into a later turn.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


_FOREGROUND = ("_fire_stream_delta", "_fire_reasoning_delta", "_emit_interim_assistant_message", "tool_progress_callback",
               "tool_start_callback", "tool_complete_callback", "_touch_activity")


class RuntimeProgress:
    """Belongs to ONE turn: its sinks are the ones wired when the host created it, never whatever the (cached, re-wired)
    agent holds later, and it ends with ``close()`` at ``run_turn`` settlement (return, error or interrupt)."""

    def __init__(self, agent: Any, runtime: str) -> None:
        self.agent, self.runtime = agent, runtime
        self._sinks = {name: getattr(agent, name, None) for name in _FOREGROUND}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """The launching turn settled: every later call is a no-op (idempotent)."""
        self._closed = True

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
        args = args if args is not None else {}
        self._call("tool_progress_callback", "tool.started", name, preview, args)
        self._call("tool_start_callback", call_id, name, args)

    def tool_completed(self, call_id: str, name: str, args: Optional[dict] = None, *, result: Any = None,
                       is_error: bool = False, duration: Optional[float] = None) -> None:
        args = args if args is not None else {}
        self._call("tool_progress_callback", "tool.completed", name, None, None,
                   duration=duration, is_error=is_error, result=result)
        self._call("tool_complete_callback", call_id, name, args, result)

    def alive(self, what: str) -> None:
        """The runtime is making progress (refreshes the activity clock without display)."""
        self._call("_touch_activity", what)
