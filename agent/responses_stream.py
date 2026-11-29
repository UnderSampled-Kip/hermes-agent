"""Responses-API streaming for the ``codex_responses`` api_mode: one raw ``responses.create(stream=True)``
request assembled into a Response-shaped result. Core Hermes transport (OpenAI Codex, xAI, GitHub Models and
other Responses endpoints), reached through ``AIAgent._run_codex_stream`` and the auxiliary client; unrelated
to the codex app-server runtime."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from contextlib import suppress
from types import SimpleNamespace
from typing import Any, Callable

from agent.runtime_host_helpers import _call_guarded
from agent.sdk_transform_bypass import bypass_sdk_request_transform
from agent.stream_diag import buffer_connect_exhausted_notice
from agent.stream_single_writer import claim_stream_writer, stream_writer_is_current

logger = logging.getLogger(__name__)
_codex_watchdog_state_var: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "codex_watchdog_state", default=None
)

_DEFAULT_STREAM_DRAIN_TIMEOUT = 2.0


def _stream_drain_timeout() -> float:
    """``agent.stream_drain_timeout`` (seconds) — how long the post-terminal SSE drain may block.

    The drain is a courtesy to Relay's finalizer, never a correctness requirement: ``final`` is fully
    assembled before it starts. A relay that never closes the socket after ``response.completed`` would
    otherwise wedge the turn until the idle watchdog discards the already-billed response (#103864).
    ``0`` skips the drain entirely.
    """
    try:
        from hermes_cli.config import load_config_readonly
        agent_cfg = load_config_readonly().get("agent")
        value = agent_cfg.get("stream_drain_timeout") if isinstance(agent_cfg, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    except Exception:
        pass
    return _DEFAULT_STREAM_DRAIN_TIMEOUT


def _codex_request_failure_details(error: BaseException) -> tuple[int | None, str]:
    """(serialized request bytes, exception class chain); the buffered ``httpx.Request`` content
    on OpenAI connection errors gives the exact byte count without logging payloads or URLs."""
    request_body_bytes: int | None = None
    exception_classes: list[str] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 8:
        seen.add(id(current))
        exception_classes.append(type(current).__name__)
        if request_body_bytes is None:
            content = None
            with suppress(Exception):
                content = getattr(getattr(current, "request", None), "content", None)
            if isinstance(content, str):
                request_body_bytes = len(content.encode("utf-8"))
            elif isinstance(content, (bytes, bytearray, memoryview)):
                request_body_bytes = len(content)
        implicit_chain = current.__cause__ is None and not current.__suppress_context__
        current = current.__context__ if implicit_chain else current.__cause__
    return request_body_bytes, " <- ".join(exception_classes)


def _prune_zero_event_retry_payload(api_kwargs: dict, attempt: int, attempts: int) -> dict:
    """#95429 criterion 3: a reconnect after an attempt that produced no stream event must not resend
    a pathological payload unchanged. Inline ``function_call_output`` strings over the per-result
    threshold (results that escaped commit-time persistence) are spilled through the standard
    policy -- bounded preview + recoverable ``<persisted-output>`` reference -- and ONE log line
    records the size delta. When nothing is prunable the resend is logged as unchanged. The
    caller's kwargs are never mutated; only the retried wire payload changes."""
    from tools.budget_config import DEFAULT_BUDGET
    from tools.tool_result_storage import maybe_persist_tool_result

    items = api_kwargs.get("input")
    if not isinstance(items, list):
        return api_kwargs
    before = len(json.dumps(items, default=str).encode("utf-8"))
    if before <= DEFAULT_BUDGET.turn_budget:
        return api_kwargs
    pruned_items, pruned = [], 0
    for item in items:
        output = item.get("output") if isinstance(item, dict) and item.get("type") == "function_call_output" else None
        if isinstance(output, str):
            replaced = maybe_persist_tool_result(content=output, tool_name="codex_zero_event_retry",
                                                 tool_use_id=str(item.get("call_id") or "call"),
                                                 config=DEFAULT_BUDGET, threshold=DEFAULT_BUDGET.default_result_size)
            if replaced != output:
                item, pruned = {**item, "output": replaced}, pruned + 1
        pruned_items.append(item)
    if not pruned:
        logger.warning("Codex zero-event retry (attempt %s/%s): no prunable tool output; resending payload "
                       "unchanged (serialized_input_bytes=%s, model=%s)", attempt, attempts, before, api_kwargs.get("model"))
        return api_kwargs
    after = len(json.dumps(pruned_items, default=str).encode("utf-8"))
    logger.warning("Codex zero-event retry (attempt %s/%s): spilled %d oversized tool output(s) before reconnect, "
                   "serialized_input_bytes=%s -> %s (model=%s)", attempt, attempts, pruned, before, after,
                   api_kwargs.get("model"))
    return {**api_kwargs, "input": pruned_items}


# --- Event-driven Responses streaming -----------------------------------------
# The SDK's ``responses.stream(...)`` helper rebuilds a typed Response from ``response.completed.response.output``
# and crashes when it is null. We consume raw ``responses.create(stream=True)`` SSE events and assemble the final
# response from ``output_item.done``, so the terminal ``output`` may be null / [] / a string / absent.


def _event_field(event: Any, name: str, default: Any = None) -> Any:
    """Field access for attr-style (SDK objects) and dict (raw JSON) events/items."""
    value = getattr(event, name, None)
    if value is None and isinstance(event, dict):
        value = event.get(name, default)
    return value if value is not None else default


_CODEX_PROGRESS_DELTA_TYPES = frozenset({
    "response.output_text.delta", "response.reasoning_summary_text.delta", "response.text.delta",
    "response.audio.delta", "response.function_call_arguments.delta", "response.reasoning_text.delta",
    "response.refusal.delta",
})


def _codex_event_has_content(event: Any) -> bool:
    """Whether a Codex Responses event carries substantive forward progress.

    Lifecycle/keepalive frames and empty structural deltas prove transport
    liveness, but do not mean the model has begun producing its response.
    """
    event_type = _event_field(event, "type")
    if event_type in _CODEX_PROGRESS_DELTA_TYPES:
        return bool(_event_field(event, "delta"))
    if event_type == "response.output_item.added":
        item = _event_field(event, "item")
        return "function_call" in str(_event_field(item, "type") or "") and any(
            bool(_event_field(item, field)) for field in ("id", "call_id", "name", "arguments"))
    return False


def _raise_stream_error(event: Any) -> None:
    """Raise ``_StreamErrorEvent`` from a ``type=error`` SSE frame. The spec puts code/message/param at the
    top level, but the SDK and several proxies nest them under ``error``; read top-level first, then the envelope."""
    from run_agent import _StreamErrorEvent
    nested = _event_field(event, "error")

    def _error_field(name: str) -> Any:
        value = _event_field(event, name)
        return _event_field(nested, name) if value is None and nested is not None else value
    raw_message = _error_field("message")
    message = (str(raw_message) if raw_message is not None else "stream emitted error event").strip() or "stream emitted error event"
    raise _StreamErrorEvent(message, code=_error_field("code"), param=_error_field("param"))


def _message_phase(item: Any) -> str | None:
    phase = _event_field(item, "phase", None)
    return phase.strip().lower() if isinstance(phase, str) else None


def _output_text_of(item: Any) -> str:
    """Concatenated ``output_text`` parts of a message item ("" if content is not a list)."""
    content_parts = _event_field(item, "content", [])
    parts = content_parts if isinstance(content_parts, list) else []
    return "".join(
        str(_event_field(part, "text", "") or "") for part in parts if _event_field(part, "type", "") == "output_text"
    ).strip()


class _CodexResponseAssembler:
    """Assemble a Response-shaped ``SimpleNamespace`` from raw Responses SSE events.

    Only ``usage`` / ``status`` / ``id`` / ``service_tier`` are read from the terminal frame — never ``response.output``. Output
    items come from ``output_item.done``, or are synthesized from text deltas, or settled from function calls
    announced via ``output_item.added`` but never confirmed (some backends omit per-item done events on success)."""

    has_tool_calls = first_delta_fired = saw_terminal = False
    next_output_sequence = 0
    active_message_phase: str | None = None
    # Reasoning summary parts carry no separator; a summary_index change is where the blank line belongs.
    active_summary_index: Any = None
    terminal_status: str = "completed"
    terminal_usage = terminal_response_id = terminal_incomplete_details = terminal_error = None
    terminal_service_tier = None  # the tier the backend SERVED (may differ from the one requested)
    # terminal_status defaults to "completed", so settlement needs an explicitly observed response.completed frame.
    saw_response_completed = False
    # An assistant answer message item was announced (output_item.added, not commentary/analysis): its text deltas
    # are real answer text even when its done event never arrives. Bare output_text deltas carry no such proof.
    saw_answer_item_added = False

    def __init__(self, *, model, on_text_delta, on_reasoning_delta, on_commentary_message, on_first_delta):
        self.model, self.on_text_delta, self.on_reasoning_delta = model, on_text_delta, on_reasoning_delta
        self.on_commentary_message, self.on_first_delta = on_commentary_message, on_first_delta
        self.output_items: list[Any] = []
        # output_index / first-observed sequence per output item, in lockstep, so settled pending calls merge
        # back in stream order.
        self.output_indexes, self.output_sequences = [], []
        self.text_deltas, self.commentary_text_deltas = [], []
        # pending_function_calls: announced-but-unconfirmed function calls keyed by item id. announced_output_order:
        # first-observed (sequence, output_index) per announced item id so a later .done keeps its announced position.
        self.pending_function_calls: dict[str, dict[str, Any]] = {}
        self.announced_output_order: dict[str, tuple] = {}
        # Phase per announced message item id: a delta that names its item keeps that item's phase even after a
        # later item (a function call) was announced, so commentary is never fused into the answer text.
        self.message_phases: dict[str, str | None] = {}

    def _safe(self, cb: Callable | None, label: str, *args: Any) -> None:
        _call_guarded(cb, f"Codex stream {label} raised", args=args)

    def _on_item_added(self, event: Any, event_type: str) -> None:
        item = _event_field(event, "item")
        item_type = _event_field(item, "type", "")
        self.active_message_phase = _message_phase(item) if item_type == "message" else None
        if item_type == "message" and self.active_message_phase not in ("commentary", "analysis"):
            self.saw_answer_item_added = True
        if self.active_message_phase == "commentary":
            self.commentary_text_deltas = []
        # Record first-observed ordering for EVERY announced item; .done must reuse it or a mixed
        # announced/pending stream without output_index values reorders the calls.
        item_id = str(_event_field(item, "id", ""))
        if item_id and item_type == "message":
            self.message_phases[item_id] = self.active_message_phase
        if item_id and item_id not in self.announced_output_order:
            self.announced_output_order[item_id] = (self.next_output_sequence, _event_field(event, "output_index"))
            self.next_output_sequence += 1
        if "function_call" in str(item_type):
            self.has_tool_calls = True
            if item_id:
                announced_sequence, announced_index = self.announced_output_order[item_id]
                self.pending_function_calls[item_id] = {
                    "item": item, "arguments": str(_event_field(item, "arguments", "") or ""),
                    "output_index": announced_index, "sequence": announced_sequence,
                }

    def _on_text_delta(self, event: Any, event_type: str) -> None:
        delta_text = _event_field(event, "delta", "")
        if not delta_text:
            return
        # Harmony commentary/analysis text is mid-turn narration, never the final answer: route to the
        # reasoning callback, keep only the item for replay.
        phase = self.message_phases.get(str(_event_field(event, "item_id", "") or ""), self.active_message_phase)
        if phase == "commentary":
            self.commentary_text_deltas.append(delta_text)
            # Legacy fallback when no first-class commentary consumer is installed.
            if self.on_commentary_message is None:
                self._safe(self.on_reasoning_delta, "on_reasoning_delta", delta_text)
        elif phase == "analysis":
            self._safe(self.on_reasoning_delta, "on_reasoning_delta", delta_text)
        else:
            self.text_deltas.append(delta_text)
            if self.has_tool_calls:
                return
            if not self.first_delta_fired:
                self.first_delta_fired = True
                self._safe(self.on_first_delta, "on_first_delta")
            self._safe(self.on_text_delta, "on_text_delta", delta_text)

    def _on_refusal_delta(self, event: Any, event_type: str) -> None:
        # ``response.refusal.delta``: the model declined and streams its explanation on the refusal
        # channel instead of output_text. It is answer text — a refusal-only stream must not end
        # with zero content and "did not emit a terminal response". The done item's ``refusal``
        # part is read by the normalizer; the deltas cover backends that omit the done item.
        refusal_text = _event_field(event, "delta", "")
        if isinstance(refusal_text, str) and refusal_text:
            self.text_deltas.append(refusal_text)

    def _pending_function_key(self, item_id: str, output_index: Any) -> str | None:
        if item_id in self.pending_function_calls:
            return item_id
        # Some Responses backends rotate opaque item IDs between SSE events. The response-local
        # output_index still identifies the call, including index zero.
        if output_index is not None:
            return next((key for key, pending in self.pending_function_calls.items()
                         if pending["output_index"] == output_index), None)
        return None

    def _on_function_call(self, event: Any, event_type: str) -> None:
        self.has_tool_calls = True
        key = self._pending_function_key(str(_event_field(event, "item_id", "")),
                                         _event_field(event, "output_index"))
        pending = self.pending_function_calls.get(key)
        if pending is None:
            return  # the item itself lands on output_item.done
        if "delta" in event_type:
            pending["arguments"] += _event_field(event, "delta", "") or ""
        elif event_type.endswith("function_call_arguments.done"):
            # Authoritative for the accumulated string; an explicit "" (zero-arg call) counts, only a
            # missing field keeps the streamed deltas.
            if (done_args := _event_field(event, "arguments", None)) is not None:
                pending["arguments"] = str(done_args)

    def _on_reasoning_delta(self, event: Any, event_type: str) -> None:
        reasoning_text = _event_field(event, "delta", "")
        if not reasoning_text or self.on_reasoning_delta is None:
            return
        summary_index = _event_field(event, "summary_index")
        if summary_index is not None:
            if self.active_summary_index is not None and summary_index != self.active_summary_index:
                reasoning_text = f"\n\n{reasoning_text}"
            self.active_summary_index = summary_index
        self._safe(self.on_reasoning_delta, "on_reasoning_delta", reasoning_text)

    def _on_item_done(self, event: Any, event_type: str) -> None:
        done_item = _event_field(event, "item")
        if done_item is None:
            return
        self.output_items.append(done_item)
        # Reuse the announced position when known (fresh tail sequence for unannounced items); the .done
        # event's own output_index wins over the announced one.
        done_id = str(_event_field(done_item, "id", ""))
        announced_sequence, announced_index = self.announced_output_order.get(done_id, (None, None))
        pending_keys = []
        if "function_call" in str(_event_field(done_item, "type", "")):
            done_call_id = _event_field(done_item, "call_id", "")
            if isinstance(done_call_id, str) and done_call_id.strip():
                # A stable call_id is exclusive: conflicting item/index identities
                # must not evict unrelated calls, even when no alias matches.
                pending_keys = [key for key, pending in self.pending_function_calls.items()
                                if _event_field(pending["item"], "call_id") == done_call_id]
                # An announcement that carried no call_id cannot contradict this one, so the
                # positional match argument events use is the only evidence left for it.
                if not pending_keys:
                    pending_key = self._pending_function_key(done_id, _event_field(event, "output_index"))
                    if pending_key is not None and not _event_field(
                            self.pending_function_calls[pending_key]["item"], "call_id"):
                        pending_keys = [pending_key]
                announced_sequence, announced_index = None, None
            else:
                # Without a stable call_id, retain item-id then index association,
                # as used by argument events (which never carry a call_id).
                pending_key = self._pending_function_key(done_id, _event_field(event, "output_index"))
                if pending_key is not None:
                    pending_keys = [pending_key]
            if pending_keys:
                announced_alias = min((self.pending_function_calls[key] for key in pending_keys),
                                      key=lambda pending: pending["sequence"])
                announced_sequence, announced_index = announced_alias["sequence"], announced_alias["output_index"]
        if announced_sequence is None:
            announced_sequence, self.next_output_sequence = self.next_output_sequence, self.next_output_sequence + 1
        self.output_indexes.append(_event_field(event, "output_index", announced_index))
        self.output_sequences.append(announced_sequence)
        # The done payload is authoritative for every pending alias of this call.
        for pending_key in pending_keys:
            self.pending_function_calls.pop(pending_key, None)
        if _message_phase(done_item) == "commentary" and self.on_commentary_message is not None:
            commentary_text = "".join(self.commentary_text_deltas).strip() or _output_text_of(done_item)
            if commentary_text:
                self._safe(self.on_commentary_message, "on_commentary_message", commentary_text)
            self.commentary_text_deltas = []

    def _on_terminal(self, event: Any, event_type: str) -> bool:
        self.saw_terminal = True
        resp_obj = _event_field(event, "response")
        if resp_obj is not None:
            self.terminal_usage, self.terminal_response_id = _event_field(resp_obj, "usage"), _event_field(resp_obj, "id")
            self.terminal_service_tier = _event_field(resp_obj, "service_tier")
            rstatus = _event_field(resp_obj, "status")
            if isinstance(rstatus, str):
                self.terminal_status = rstatus
            if event_type == "response.incomplete":
                self.terminal_incomplete_details = _event_field(resp_obj, "incomplete_details")
            elif event_type == "response.failed":
                self.terminal_error = _event_field(resp_obj, "error")
        self.saw_response_completed = self.saw_response_completed or event_type == "response.completed"
        self.terminal_status = self.terminal_status or event_type.removeprefix("response.")
        return True

    # Exact-type handlers first, then substring-matched ones in priority order. ``error`` frames
    # carry the provider's real failure reason; raise so the credential pool + classifier see the body.
    _EXACT_HANDLERS = {
        "error": lambda self, event, event_type: _raise_stream_error(event),
        "response.output_item.added": _on_item_added, "response.output_item.done": _on_item_done,
        "response.completed": _on_terminal, "response.incomplete": _on_terminal, "response.failed": _on_terminal,
        "response.refusal.delta": _on_refusal_delta,
    }
    _FUZZY_HANDLERS = (
        (lambda t: "output_text.delta" in t, _on_text_delta), (lambda t: "function_call" in t, _on_function_call),
        (lambda t: "reasoning" in t and "delta" in t, _on_reasoning_delta),
    )

    def feed(self, event: Any) -> bool:
        """Process one event; True when the stream hit a terminal frame."""
        event_type = _event_field(event, "type", "")
        event_type = event_type if isinstance(event_type, str) else ""
        handler = self._EXACT_HANDLERS.get(event_type) or next((h for m, h in self._FUZZY_HANDLERS if m(event_type)), None)
        return bool(handler(self, event, event_type)) if handler is not None else False

    def _settled_output(self) -> list[Any]:
        """Merge .done items with settled pending calls, keeping stream order."""
        indexed = list(zip(self.output_indexes, self.output_sequences, self.output_items))
        for pending in self.pending_function_calls.values():
            item = pending["item"]
            indexed.append((pending.get("output_index"), pending["sequence"], SimpleNamespace(
                type="function_call", id=_event_field(item, "id", None), call_id=_event_field(item, "call_id", None),
                name=_event_field(item, "name", None), status="completed",
                # Empty/whitespace arguments become "{}" so zero-delta calls stay executable; malformed
                # non-empty JSON passes through untouched.
                arguments=(pending["arguments"] or "").strip() or "{}",
            )))
        # output_index is optional: protocol order only when every entry has one, else wire order.
        if all(entry[0] is not None for entry in indexed):
            with suppress(TypeError):  # non-comparable index values: keep wire order
                indexed.sort(key=lambda entry: entry[0])
        else:
            indexed.sort(key=lambda entry: entry[1])
        return [entry[2] for entry in indexed]

    def result(self) -> SimpleNamespace:
        # Successful completion orders all output, even when no calls remain pending.
        # Done items stay authoritative; only successful streams settle missing done events.
        output: list[Any] = self._settled_output() if self.saw_response_completed else list(self.output_items)
        # Plain text deltas with no output at all: synthesize one message item. Beside tool calls and commentary
        # items, only an ANNOUNCED answer message whose done event never came is recovered, or the text said around
        # a call is dropped from the turn (#143893); bare output_text beside commentary stays narration (length).
        # The recovery needs a terminal frame: a stream cut mid-turn (no terminal, a call still pending) must raise
        # below and retry, never end the turn on the cut-off sentence with the call silently lost.
        if self.text_deltas and (
                (not output and not self.has_tool_calls)
                or (self.saw_terminal and self.saw_answer_item_added and not any(
                    _event_field(item, "type", "") == "message"
                    and _message_phase(item) not in ("commentary", "analysis") for item in output))):
            content = [SimpleNamespace(type="output_text", text="".join(self.text_deltas))]
            message = SimpleNamespace(type="message", role="assistant", status="completed", content=content)
            first_call = next((i for i, item in enumerate(output)
                               if "function_call" in str(_event_field(item, "type", ""))), len(output))
            output.insert(first_call, message)
        # No terminal frame AND no usable content = truncated / rejected stream.
        if not self.saw_terminal and not output:
            raise RuntimeError("Codex Responses stream did not emit a terminal response")
        return SimpleNamespace(
            output=output, output_text="".join(self.text_deltas), usage=self.terminal_usage, status=self.terminal_status,
            id=self.terminal_response_id, model=self.model, incomplete_details=self.terminal_incomplete_details,
            error=self.terminal_error, service_tier=self.terminal_service_tier)


def _consume_codex_event_stream(
    event_iter: Any, *, model: str, on_text_delta=None, on_reasoning_delta=None, on_commentary_message=None,
    on_first_delta=None, on_event=None, interrupt_check=None,
) -> SimpleNamespace:
    """Consume a Codex Responses SSE stream into a Response-shaped ``SimpleNamespace`` (see
    :class:`_CodexResponseAssembler`; ``status`` is ``completed`` when the stream ended with content but no
    terminal frame; ``model`` comes from kwargs).

    Callbacks: ``on_text_delta`` per output_text delta, suppressed once a function_call is seen;
    ``on_reasoning_delta`` for reasoning and ``phase=analysis`` deltas (also commentary without a commentary
    callback); ``on_commentary_message`` once per completed ``phase=commentary`` message, before any following
    tool item; ``on_first_delta`` one-shot; ``on_event`` every event before any processing; ``interrupt_check()``
    True breaks the loop and may raise ``TimeoutError`` / ``InterruptedError`` for request retirement that
    must not become a partial final response."""
    assembler = _CodexResponseAssembler(model=model, on_text_delta=on_text_delta, on_reasoning_delta=on_reasoning_delta,
                                        on_commentary_message=on_commentary_message, on_first_delta=on_first_delta)
    for event in event_iter:
        if on_event is not None:
            try:
                on_event(event)
            except (TimeoutError, InterruptedError):
                raise  # watchdog / cancellation control flow must propagate
            except Exception:
                logger.debug("Codex stream on_event hook raised", exc_info=True)
        if (interrupt_check is not None and interrupt_check()) or assembler.feed(event):
            break
    return assembler.result()


def _sanitize_consumer_codex_request(agent: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Drop fields the ChatGPT OAuth Codex endpoint rejects, at the final wire boundary (after Relay /
    middleware / ``request_overrides``): a late ``prompt_cache_retention``, top-level or nested in
    ``extra_body``, would otherwise HTTP 400 a valid follow-up."""
    sanitized = dict(request)
    # getattr: run_codex_stream is also driven with stand-in agents carrying only the attrs a path needs.
    backend_predicate = getattr(agent, "_is_codex_backend", None)
    if not (callable(backend_predicate) and bool(backend_predicate())):
        return sanitized
    dropped_from = ["top-level"] if "prompt_cache_retention" in sanitized else []
    sanitized.pop("prompt_cache_retention", None)
    # Copy before editing (caller's mapping must not mutate); drop when emptied.
    extra_body = sanitized.get("extra_body")
    if isinstance(extra_body, dict) and "prompt_cache_retention" in extra_body:
        sanitized["extra_body"] = {k: v for k, v in extra_body.items() if k != "prompt_cache_retention"}
        if not sanitized["extra_body"]:
            sanitized.pop("extra_body")
        dropped_from.append("extra_body")
    if dropped_from:
        logger.warning("Dropped unsupported prompt_cache_retention at consumer Codex wire boundary (model=%s, via %s).",
                       sanitized.get("model", getattr(agent, "model", "unknown")), ", ".join(dropped_from))
    return sanitized


def run_codex_stream(agent, api_kwargs: dict, client: Any = None, on_first_delta=None):
    """One streaming Responses API request over raw ``responses.create(stream=True)`` events."""
    import httpx as _httpx
    from openai import APIConnectionError as _APIConnectionError
    from agent import relay_llm
    transport_errors = (_httpx.RemoteProtocolError, _httpx.ReadTimeout, _httpx.ReadError, _httpx.ConnectError, ConnectionError)
    active_client = client or agent._ensure_primary_openai_client(reason="codex_stream_direct")
    max_stream_retries, model = 1, api_kwargs.get("model")
    # Accumulate streamed text so callers / compat shims can read it.
    agent._codex_streamed_text_parts: list = []
    # Retirement token for THIS request (installed by ``interruptible_api_call``). A watchdog that kills the
    # connection clears the agent-level token, so a worker still draining frames can tell it was retired.
    # ``None`` = no watchdog; every check passes.
    watchdog_state = _codex_watchdog_state_var.get()
    request_token = (
        watchdog_state.token
        if watchdog_state is not None
        else getattr(agent, "_active_codex_stream_request_token", None)
    )
    # Delta-sink claim for the CURRENT physical attempt (None until the stream opens). A newer attempt that
    # claims the sink supersedes this token; that only silences OUR live callbacks — consumption continues,
    # because stopping here handed the gateway a "completed" response missing its tail (#69486).
    writer_token = {"value": None, "raw_stream": None, "superseded_logged": False}

    def _request_is_current() -> bool:
        return request_token is None or getattr(agent, "_active_codex_stream_request_token", None) is request_token

    def _writer_is_current() -> bool:
        token = writer_token["value"]
        if token is None or stream_writer_is_current(agent, token):
            return True
        if not writer_token["superseded_logged"]:
            writer_token["superseded_logged"] = True
            logger.warning("Codex streaming attempt superseded by a newer stream; suppressing its live deltas while "
                           "consuming to completion so the final response is not truncated (model=%s).",
                           api_kwargs.get("model", "unknown"))
        return False

    def _fenced(fn: Callable[[Any], None]) -> Callable[[Any], None]:
        """Wrap a callback so a retired request's late frames never reach the agent."""
        return lambda value: fn(value) if _request_is_current() else None

    def _live(fn: Callable[..., None]) -> Callable[..., None]:
        """Wrap a live-display callback so a superseded writer's frames never reach the sink (retired ones neither)."""
        return lambda *args: fn(*args) if _request_is_current() and _writer_is_current() else None

    def _on_text_delta(text: str) -> None:
        agent._codex_streamed_text_parts.append(text)
        if _writer_is_current():
            agent._fire_stream_delta(text)

    def _on_event(event: Any) -> None:  # TTFB/activity touch — once per SSE event.
        now = time.time()
        # Lifecycle frames can precede text, so the first accepted parsed event is the Responses
        # equivalent of Chat Completions' first chunk. Preserve the per-attempt reset; the ``_fenced``
        # wrapper around this callback already keeps a retired worker from overwriting a newer request.
        if getattr(agent, "_last_api_first_chunk_at", None) is None:
            agent._last_api_first_chunk_at = now
        has_progress = _codex_event_has_content(event)
        first_event = first_progress = False
        if watchdog_state is not None:
            with watchdog_state.lock:
                first_event = watchdog_state.last_event_ts is None
                watchdog_state.last_event_ts = now
                if has_progress:
                    first_progress = watchdog_state.last_progress_ts is None
                    watchdog_state.last_progress_ts = now
                    if watchdog_state.phase_aware:
                        watchdog_state.retry_started_ts = None
        if first_event:
            logger.info("Codex stream first parsed event at %.3f (attempt=%s/%s, model=%s)",
                now, attempt + 1, max_stream_retries + 1, model)
        if first_progress:
            logger.info("Codex stream first substantive progress at %.3f (attempt=%s/%s, model=%s)",
                now, attempt + 1, max_stream_retries + 1, model)
        agent._touch_activity("receiving stream response")

    def _interrupt_or_superseded() -> bool:
        # A retired request must NOT break out of the consume loop (that returns a partial ``final`` with
        # status "completed"); raise so the watchdog's TimeoutError is seen.
        if not _request_is_current():
            raise TimeoutError("Codex Responses stream request retired before terminal response")
        return bool(agent._interrupt_requested)

    def _open_codex_stream(next_api_kwargs: dict[str, Any]):
        from hermes_cli.providers import is_actual_route

        if is_actual_route(
            getattr(agent, "provider", ""),
            str(getattr(active_client, "base_url", "") or ""),
        ):
            raise ValueError(
                "Actual requests require Chat Completions; refusing to call /responses."
            )
        stream_kwargs = _sanitize_consumer_codex_request(agent, next_api_kwargs)
        stream_kwargs["stream"] = True
        return active_client.responses.create(**bypass_sdk_request_transform(stream_kwargs))

    def _log_failure(exc: BaseException) -> None:
        request_body_bytes, exception_chain = _codex_request_failure_details(exc)
        logger.warning("Codex Responses request failed: serialized_request_body_bytes=%s stream_opened=%s "
                       "exception_chain=%s model=%s attempt=%s", "unknown" if request_body_bytes is None else request_body_bytes,
                       str(writer_token["value"] is not None).lower(), exception_chain, getattr(agent, "model", "unknown"),
                       f"{attempt + 1}/{max_stream_retries + 1}")
        if writer_token["value"] is None:
            # No stream ever opened: the user gets one line naming host/attempts/size (#97548).
            buffer_connect_exhausted_notice(
                agent, exc, attempts=attempt + 1,
                base_url=getattr(active_client, "base_url", None) or getattr(agent, "base_url", ""))

    def _codex_stream_created(_raw_stream: Any) -> None:
        # Claim the delta sink for THIS attempt; a newer attempt supersedes this token.
        writer_token["value"] = claim_stream_writer(agent)
        writer_token["raw_stream"] = _raw_stream
        logger.debug("Codex stream opened (attempt=%s/%s, model=%s)",
            attempt + 1, max_stream_retries + 1, model)

    def _drain_for_finalizer(event_stream: Any) -> None:
        # The final response is already assembled. Keep the finalizer drain on THIS owner thread:
        # moving the reader to a daemon thread and later closing from here releases the FD under that
        # thread's SSL BIO (#127390, same class as #29507). A tiny watchdog may only shutdown() the
        # socket; shutdown wakes this owner-thread read without releasing the descriptor.
        budget = _stream_drain_timeout()
        if budget <= 0:
            return
        from agent.agent_runtime_helpers import _socket_from_response

        # Only the raw SDK stream carries ``.response``; any lookup failure means "not interruptible".
        try:
            sock = _socket_from_response(getattr(writer_token.get("raw_stream"), "response", None))
        except Exception:
            sock = None
        if sock is None:
            # Without a shutdown-capable socket a synchronous drain could become unbounded. The drain
            # is only for Relay's finalizer, so skip it and let the owner-thread finally close below.
            logger.debug("Codex post-terminal drain skipped: no interruptible stream socket found. %s",
                         agent._client_log_context())
            return

        timed_out = threading.Event()

        def _wake_owner() -> None:
            timed_out.set()
            # FD-safe from a stranger thread: never close here. The owner continues the iteration,
            # observes EOF/error, and performs the real close from the same thread that was reading.
            from agent.agent_runtime_helpers import _shutdown_socket
            _shutdown_socket(sock)

        watchdog = threading.Timer(budget, _wake_owner)
        watchdog.name = "codex-post-terminal-watchdog"
        watchdog.daemon = True
        try:
            watchdog.start()
            for _ignored in event_stream:
                pass
        except (*transport_errors, _APIConnectionError) as exc:
            # A timeout-triggered shutdown is the expected wakeup, not another provider failure. Other
            # transport failures still get the old diagnostic, but none may discard the completed response.
            if not timed_out.is_set():
                if not isinstance(exc, transport_errors):
                    _log_failure(exc)
                logger.warning(
                    "Codex Responses stream transport finalization failed after a terminal response was already "
                    "received; returning the completed response instead of retrying. %s error=%s",
                    agent._client_log_context(), exc,
                )
        except Exception:
            logger.debug("Codex Responses stream finalization failed after a terminal response", exc_info=True)
        finally:
            # cancel() wins if the budget has not fired; join() also waits for an already-running shutdown
            # callback, preserving shutdown-before-close ordering at the exact timeout boundary. A failed
            # or interrupted start() leaves no thread (ident None) to join.
            watchdog.cancel()
            if watchdog.ident is not None:
                watchdog.join()

        if timed_out.is_set():
            logger.warning(
                "Codex Responses stream remained open %.1fs after a terminal response "
                "(agent.stream_drain_timeout); shut down its socket and completed cleanup on the owner thread. %s",
                budget, agent._client_log_context(),
            )

    def _close_event_stream(event_stream: Any) -> None:
        close_fn = getattr(event_stream, "close", None)  # None while connect never succeeded
        try:
            if callable(close_fn):
                close_fn()
        except Exception:
            # A failed close can leave this connection checked out of the httpx pool while the caller
            # reuse-caches the client; poison the slot so close really closes the pool. ``client is None``
            # is the shared primary client — never force-shut.
            if client is not None:
                agent._abort_request_openai_client(active_client, reason="codex_stream_close_failed")
    show_commentary = getattr(agent, "show_commentary", True)
    wants_commentary = getattr(agent, "interim_assistant_callback", None) is not None and show_commentary
    on_commentary_message = _live(agent._fire_streamed_codex_commentary) if wants_commentary else None
    call_role = ("delegated" if getattr(agent, "is_subagent", False)
                 else "fallback" if int(getattr(agent, "_fallback_index", 0) or 0) > 0 else "primary")
    for attempt in range(max_stream_retries + 1):
        if not _request_is_current():
            raise TimeoutError("Codex Responses stream request retired before retry")
        if agent._interrupt_requested:
            raise InterruptedError("Agent interrupted before Codex stream retry")
        if attempt > 0 and watchdog_state is not None and watchdog_state.phase_aware:
            # One origin for the whole physical attempt: lifecycle frames may change
            # diagnostics, but cannot restart the first-progress budget.
            with watchdog_state.lock:
                watchdog_state.retry_started_ts = time.time()
                watchdog_state.last_event_ts = None
                watchdog_state.last_progress_ts = None
                logger.info("Codex physical stream retry at %.3f (attempt=%s/%s, model=%s)",
                    watchdog_state.retry_started_ts, attempt + 1, max_stream_retries + 1, model)
        intercepted_events: list = []
        writer_token["value"] = writer_token["raw_stream"] = event_stream = None
        writer_token["superseded_logged"] = False
        try:
            try:
                event_stream = relay_llm.stream(
                    dict(api_kwargs), _open_codex_stream,
                    session_id=str(getattr(agent, "session_id", "") or ""),
                    name=str(getattr(agent, "provider", "") or "codex"), model_name=str(model or ""),
                    finalizer=lambda: _consume_codex_event_stream(list(intercepted_events), model=model),
                    on_stream_created=_codex_stream_created, on_chunk=intercepted_events.append,
                    chunk_adapter=lambda chunk: chunk,
                    completed_response_predicate=lambda r: bool(hasattr(r, "output") and not hasattr(r, "__iter__")),
                    metadata={"api_mode": "codex_responses", "call_role": call_role, "retry_count": attempt,
                              "api_request_id": getattr(agent, "_current_api_request_id", None)},
                    defer_logical_completion=True,
                )
                final = _consume_codex_event_stream(
                    event_stream, model=model, on_text_delta=_fenced(_on_text_delta),
                    on_reasoning_delta=_live(agent._fire_reasoning_delta), on_commentary_message=on_commentary_message,
                    on_first_delta=_live(on_first_delta) if on_first_delta is not None else None,
                    on_event=_fenced(_on_event), interrupt_check=_interrupt_or_superseded,
                )
            except transport_errors as exc:
                if attempt >= max_stream_retries:
                    _log_failure(exc)
                    raise
                logger.debug(
                    "Codex Responses stream connect failed (attempt %s/%s); retrying. %s error=%s" if event_stream is None
                    else "Codex Responses stream transport failed mid-iteration (attempt %s/%s); retrying. %s error=%s",
                    attempt + 1, max_stream_retries + 1, agent._client_log_context(), exc,
                )
                if not intercepted_events:  # zero-event attempt: never resend a pathological payload silently
                    api_kwargs = _prune_zero_event_retry_payload(api_kwargs, attempt + 1, max_stream_retries + 1)
                continue
            except RuntimeError:
                # "No terminal response"; Relay may still hold a finalizer-assembled response.
                if event_stream is not None and event_stream.final_response is not None:
                    return event_stream.final_response
                raise
            except _APIConnectionError as exc:
                # The SDK wraps every connect/receive failure (``raise APIConnectionError from err``), so the
                # raw ``transport_errors`` branch above never sees a pre-stream failure. Before the stream
                # opened nothing is billed, so one fresh physical request is safe (#103673); once the writer
                # token is claimed the inference may already be billed, so mid-stream failures still raise.
                if (attempt < max_stream_retries and writer_token["value"] is None
                        and isinstance(exc.__cause__, _httpx.TransportError)):
                    logger.debug(
                        "Codex Responses pre-stream connect failed (attempt %s/%s); retrying. %s error=%s",
                        attempt + 1, max_stream_retries + 1, agent._client_log_context(), exc,
                    )
                    continue
                _log_failure(exc)
                raise
            if not agent._interrupt_requested:
                _drain_for_finalizer(event_stream)
            if final.status in {"incomplete", "failed"}:
                logger.warning("Codex Responses stream terminal status=%s "
                               "(incomplete_details=%s, error=%s, streamed_chars=%d). %s",
                               final.status, final.incomplete_details, final.error,
                               sum(len(p) for p in agent._codex_streamed_text_parts), agent._client_log_context())
            return final
        finally:
            # relay_llm.stream is ManagedLlmStream, whose close() always owns the provider stream; only
            # when construction itself failed (event_stream None) may a raw stream be left to close here.
            if event_stream is None:
                _close_event_stream(writer_token.get("raw_stream"))
            else:
                _close_event_stream(event_stream)


__all__ = [
    "_consume_codex_event_stream",
    "run_codex_stream",
]
