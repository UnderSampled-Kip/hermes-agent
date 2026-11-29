"""Portable export of a conversation's CURRENT working context, built by the runtime that holds it.

A runtime's working context after compaction is not Hermes' transcript mirror: ordinary Hermes replays its own active
rows (compaction summary, retained rows, recent turns), a native runtime holds its own compacted session (Claude
Code's summary plus preserved segment, a Codex thread's opaque compaction plus later items). ``export_context`` asks the
SOURCE runtime for a portable copy of that state (``AgentRuntime.export_context``); a destination decides what to do
with it (``render_context`` with its own budget for a seed). Core only selects the source, admits the work, hands the
source a read-only ``ContextSource`` and keeps the exact-once rules: native items cover Hermes rows through the
runtime's binding checkpoint, Hermes rows after it are appended once, and the unanswered current request is separate.
A native session started fresh holds the rows before it only through its seed, which its native history does not
keep. When the seed was another runtime's export, the destination keeps what it received (``RenderedContext.carried``,
stored with its binding: ``imported_record``) and its own export carries exactly that before its own items; a session
seeded from the Hermes transcript carries those Hermes rows instead (``inherit_host_rows``).

Export never changes the source: no binding, transcript or native session is written, and a native runtime reads its
own files or works on a disposable copy. Fidelity says what kind of evidence the export is, never that the destination
will behave identically: ``native_readable`` (the runtime's own readable context), ``model_generated`` (a checkpoint the
source model wrote from its native context) or ``recovery_packet`` (explicitly incomplete; the destination should
retrieve earlier Hermes history and form its own working summary).
"""
from __future__ import annotations

import copy
import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

FIDELITIES = ("native_readable", "model_generated", "recovery_packet")
_CONVERSATION_ROLES = frozenset({"user", "assistant", "tool"})


class ContextExportError(RuntimeError):
    """No portable export: the source is unknown, unloaded, unsupported or its native state is unreadable."""


@dataclass(frozen=True)
class ContextSource:
    """Read-only view of one Hermes conversation for its source runtime: the active model history (``_row_id``
    stamped; never the display history), the session's ``model_config`` (bindings) and recorded route. ``messages``
    excludes the unanswered current request, held separately. Every accessor returns copies."""
    session_id: str
    _messages: tuple = ()
    _model_config: Any = None
    _route: Any = None
    _current: Any = None

    @property
    def messages(self) -> list[dict]:
        return copy.deepcopy(list(self._messages))

    @property
    def model_config(self) -> dict:
        return copy.deepcopy(self._model_config or {})

    @property
    def route(self) -> dict:
        return copy.deepcopy(self._route or {})

    @property
    def current_request(self) -> Optional[dict]:
        return copy.deepcopy(self._current)

    def holds(self, row_id: Any) -> bool:
        """``row_id`` is an active row of this conversation (a checkpoint Hermes compaction or a rewind removed is not)."""
        return _is_row(row_id) and any(m.get("_row_id") == row_id for m in self._messages)

    def after(self, row_id: Any) -> list[dict]:
        """Conversation rows after ``row_id``: the turns the runtime bound at that checkpoint never saw."""
        return [copy.deepcopy(m) for m in self._messages
                if m.get("role") in _CONVERSATION_ROLES and _is_row(m.get("_row_id")) and m["_row_id"] > row_id]


@dataclass
class ContextExport:
    """One portable export. ``messages`` are ordered chat items (``role``/``content``/``tool_calls``/``tool_call_id``;
    underscore keys are provenance: ``_kind`` ``summary``/``retained``/``host_turn``/``inherited``, ``_row_id`` for a
    Hermes row, ``_covers_through`` for a native item: the newest Hermes row it can stand for, its source session's
    binding checkpoint),
    never containing ``current_request``. ``notices`` are disclosures the destination must carry with the context;
    ``omitted`` counts source items deliberately not exported, by kind; ``usage`` is a model call's receipt.
    ``omitted_before``: this conversation's Hermes rows below it were left out before the source received its context
    (its seed's omission floor); every Hermes row in ``messages`` is at or above it."""
    runtime: str
    session_id: str
    fidelity: str
    messages: list[dict] = field(default_factory=list)
    current_request: Optional[dict] = None
    native_id: Optional[str] = None
    boundary: Optional[str] = None
    notices: list[str] = field(default_factory=list)
    omitted: dict[str, int] = field(default_factory=dict)
    usage: Optional[dict] = None
    omitted_before: Optional[int] = None

    def __post_init__(self) -> None:
        if self.fidelity not in FIDELITIES:
            raise ValueError(f"fidelity must be one of {FIDELITIES}, got {self.fidelity!r}")

    def to_dict(self) -> dict:
        return asdict(self)


def _is_row(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def build_source(db: Any, session_id: str, current_request: Optional[dict] = None) -> ContextSource:
    """The source view of ``session_id`` from the store: the active model history (what Hermes would resume),
    ``model_config`` and the recorded route. A trailing user row is the unanswered current request
    (``current_request`` overrides it: the turn being submitted)."""
    from dataclasses import asdict
    from persistence.gateway.routing import gateway_runtime
    session, rows = _read_session_and_model_rows(db, session_id)
    if not session:
        raise ContextExportError(f"session {session_id!r} not found")
    messages = [m for m in rows if m.get("role") != "system"]
    current = messages.pop() if messages and messages[-1].get("role") == "user" and not messages[-1].get(
        "_compressed_summary") else None
    raw = session.get("model_config")
    try:
        model_config = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (TypeError, ValueError):
        model_config = {}
    route = {key: value for key, value in asdict(gateway_runtime(
        model_config, billing_provider=session.get("billing_provider"),
        billing_base_url=session.get("billing_base_url"))).items() if value is not None}
    return ContextSource(session_id, tuple(copy.deepcopy(messages)), model_config, route,
                         copy.deepcopy(current_request or current))


def _read_session_and_model_rows(store: Any, session_id: str) -> tuple[Optional[dict], list[dict]]:
    """The session row (as a dict) and the active model history of ``session_id``, read through a storage
    interface handle (``persistence``) or a session store exposing ``get_session``/``get_resume_conversations``."""
    if hasattr(store, "get_session") and hasattr(store, "get_resume_conversations"):
        session = store.get_session(session_id)
        return (dict(session) if session else None), (list(store.get_resume_conversations(session_id)[0]) if session else [])
    record = store.sessions.get(session_id)
    if record is None:
        return None, []
    session = {"model_config": dict(record.model_config or {}),
               "billing_provider": getattr(record, "billing_provider", None),
               "billing_base_url": getattr(record, "billing_base_url", None)}
    resume = store.messages.read_resume_conversations(session_id)
    return session, [message.as_openai_message() for message in resume.model]


def hermes_context(source: ContextSource, runtime: str = "default") -> ContextExport:
    """Ordinary Hermes' working context: its active rows, verbatim (compaction summary, retained and recent rows).
    No re-summarization; the original history stays in the Hermes session."""
    items = []
    for message in source.messages:
        if message.get("role") not in _CONVERSATION_ROLES:
            continue
        if message.get("_compressed_summary"):
            message["_kind"] = "summary"
        items.append(message)
    return ContextExport(runtime, source.session_id, "native_readable", items, source.current_request)


def append_host_turns(export: ContextExport, source: ContextSource, checkpoint: Any) -> ContextExport:
    """Append, exactly once, the Hermes rows after ``checkpoint`` (turns the source's native session never saw, run by
    another runtime). Without a checkpoint nothing can be proven unseen, so nothing is appended. The native items
    before them stand for Hermes rows through ``checkpoint`` at most (``_covers_through``; a destination that leaves
    them out can still prove a recall floor)."""
    if _is_row(checkpoint):
        for item in export.messages:
            if not (_is_row(item.get("_row_id")) or _is_row(item.get("_covers_through"))):
                item["_covers_through"] = checkpoint
        for row in source.after(checkpoint):
            row["_kind"] = "host_turn"
            export.messages.append(row)
    return export


def inherited_through(record: Any, native_id: Optional[str], owner: str) -> Optional[int]:
    """The newest Hermes row the bound native session ``native_id`` holds only through its seed, from the
    ``*_omitted_history`` record its binding keeps (None: it was not seeded). A record written before seeds were
    bounded proves a seed that cut rows but not where it ends: no export (the destination seeds from the Hermes
    transcript instead of an export that would silently lack them)."""
    from agent.runtime_history_seed import restored_omitted_floor, restored_seed_through
    through = restored_seed_through(record, native_id, owner)
    if through is None and restored_omitted_floor(record, native_id, owner) is not None:
        raise ContextExportError(f"native session {native_id} was seeded before its seed boundary was recorded")
    return through


_IMPORTED_VERSION = 1
_FIDELITY_RANK = {name: rank for rank, name in enumerate(FIDELITIES)}


def imported_record(carried: Any, native_id: Optional[str], owner: Optional[str]) -> Optional[dict]:
    """``carried`` (what a fresh native session received as its seed, ``RenderedContext.carried``) stamped with the
    native session it belongs to and the Hermes session whose rows it counts, for that session's binding. None (the
    key is cleared) unless all exist: a session seeded from the Hermes transcript, or not seeded, imported nothing."""
    if not (native_id and owner and isinstance(carried, dict) and carried.get("messages")):
        return None
    return {**copy.deepcopy(carried), "version": _IMPORTED_VERSION, "native_id": native_id, "owner": owner}


def restored_imported(record: Any, native_id: Optional[str], owner: Optional[str]) -> Optional[dict]:
    """The imported context recorded for exactly ``native_id`` under exactly ``owner`` (None: none recorded). A
    record that names this session but is unreadable is no export (``ContextExportError``), never a silent gap."""
    if not (native_id and owner and isinstance(record, dict) and record.get("native_id") == native_id
            and record.get("owner") == owner):
        return None
    messages = record.get("messages")
    if (record.get("version") != _IMPORTED_VERSION or record.get("fidelity") not in FIDELITIES
            or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages)):
        raise ContextExportError(f"native session {native_id} has an unreadable imported-context record")
    return copy.deepcopy(record)


def inherit_host_rows(export: ContextExport, source: ContextSource, through: Any,
                      imported: Optional[dict] = None) -> ContextExport:
    """Put, before the native items, what the source's native session was started from through its seed (Claude
    Code's system prompt, Codex's developer instructions), which its native history never holds: the context it
    ``imported`` from another runtime, exactly as it received it (``restored_imported``), else the Hermes rows through
    ``through``, verbatim and oldest first, so a destination budget leaves the oldest out with a floor."""
    if imported:
        return _carry_imported(export, imported)
    if not _is_row(through):
        return export
    rows = []
    for row in source.messages:
        if row.get("role") in _CONVERSATION_ROLES and _is_row(row.get("_row_id")) and row["_row_id"] <= through:
            row["_kind"] = "summary" if row.get("_compressed_summary") else "inherited"
            rows.append(row)
    if rows:
        export.messages[:0] = rows
        export.notices.append(f"The {export.runtime} session started from context carried over from earlier in this "
                              "conversation, which its native history does not hold; this conversation's Hermes rows "
                              f"through message id {through} stand in for it, followed by the session's own context.")
    return export


def _carry_imported(export: ContextExport, imported: dict) -> ContextExport:
    export.messages[:0] = copy.deepcopy(imported["messages"])
    lead = (f"The {export.runtime} session started from working context carried over from the {imported.get('runtime')}"
            f" runtime ({_LABELS[imported['fidelity']]}), which its native history does not hold; it is included here "
            "as that session received it, followed by the session's own context.")
    export.notices[:0] = [lead, *(str(n) for n in imported.get("notices") or [])]
    if _FIDELITY_RANK[imported["fidelity"]] > _FIDELITY_RANK[export.fidelity]:
        export.fidelity = imported["fidelity"]  # the export is only as exact as its least exact part
    floor = imported.get("omitted_before")
    if _is_row(floor) and all(m["_row_id"] >= floor for m in export.messages if _is_row(m.get("_row_id"))):
        export.omitted_before = floor
    return export


def choose_runtime(source: ContextSource, requested: Optional[str] = None) -> Any:
    """The runtime holding the newest working context: ``requested`` when given, else the external runtime whose
    binding checkpoint is the newest row still active in this conversation (``AgentRuntime.context_checkpoint``),
    else ordinary Hermes. The profile's current default runtime is never the answer by itself."""
    from agent.agent_runtime import DEFAULT_RUNTIME, external_runtimes, get_runtime
    if requested:
        runtime = get_runtime(requested)
        if runtime is None:
            raise ContextExportError(f"runtime {requested!r} is not registered in this profile")
        return runtime
    best, best_row = None, 0
    for runtime in external_runtimes():
        try:
            row = runtime.context_checkpoint(source.model_config)
        except Exception:
            logger.debug("runtime %s context_checkpoint failed", runtime.name, exc_info=True)
            continue
        if source.holds(row) and row > best_row:
            best, best_row = runtime, row
    return best or get_runtime(DEFAULT_RUNTIME)


def export_source(source: ContextSource, runtime: Any, *, allow_model: bool = True) -> ContextExport:
    """Run ``runtime.export_context`` as admitted work of its live generation (an unload waits for it, a retired
    generation is refused). ``allow_model=False`` forbids any model call for this request."""
    from agent.agent_runtime import _admit, _lifecycle_lock, end_runtime_turn
    external = bool(runtime.api_mode)
    if external:
        with _lifecycle_lock:
            if not _admit(source, runtime, "context_export"):
                raise ContextExportError(f"runtime {runtime.name!r} was unloaded or replaced (plugin reload)")
    try:
        export = runtime.export_context(source, allow_model=allow_model)
    finally:
        if external:
            end_runtime_turn(source)
    if export is None:
        raise ContextExportError(f"runtime {runtime.name!r} does not export its working context")
    return export


def export_session_context(db: Any, session_id: str, *, runtime: Optional[str] = None,
                           allow_model: bool = True) -> ContextExport:
    """The ``hermes sessions context`` entry point: the working context of a stored conversation from its source."""
    source = build_source(db, session_id)
    return export_source(source, choose_runtime(source, runtime), allow_model=allow_model)


# -- destination side ---------------------------------------------------------------------------------------------

_LABELS = {"native_readable": "the source runtime's own readable context",
           "model_generated": "a checkpoint the source model generated from its native context (not an exact copy)",
           "recovery_packet": "an INCOMPLETE recovery packet"}


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p if isinstance(p, str) else str(p.get("text") or "") for p in content
                         if isinstance(p, (str, dict)) and (isinstance(p, str) or p.get("text")))
    return ""


def _render_item(item: dict, tool_result_chars: int) -> tuple[str, bool]:
    """(text, clipped) of one portable item."""
    role, text = item.get("role"), content_text(item.get("content")).strip()
    if item.get("_kind") == "summary":
        return (f"[CONTEXT SUMMARY]\n{text}" if text else ""), False
    if role == "user":
        return (f"[USER]\n{text}" if text else ""), False
    if role == "assistant":
        lines = [f"[ASSISTANT]\n{text}"] if text else []
        calls = [c.get("function") or {} for c in item.get("tool_calls") or [] if isinstance(c, dict)]
        if calls:
            lines.append("[ASSISTANT called tools: " + ", ".join(
                f"{c.get('name')}({str(c.get('arguments') or '')[:_ARGUMENT_CHARS]})" for c in calls
                if c.get("name")) + "]")
        return "\n".join(lines), False
    if role == "tool":
        clipped = len(text) > tool_result_chars
        return (f"[TOOL RESULT]\n{text[:tool_result_chars] + ' …' if clipped else text}" if text else ""), clipped
    return "", False


def tool_groups(items: list[dict]) -> list[list[dict]]:
    """Items grouped so an assistant tool call and its results are kept or dropped together."""
    groups: list[list[dict]] = []
    for item in items:
        if item.get("role") == "tool" and groups and any(m.get("tool_calls") for m in groups[-1]):
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


@dataclass(frozen=True)
class RenderedContext:
    """A destination's seed text, and (only when what was left out is provably an oldest prefix of Hermes rows) the
    stored-message id below which the destination's session was NOT given this session's rows (the omission floor
    ``session_search`` serves). ``carried`` is what the text delivered, as portable items: the kept items as rendered
    (tool results and arguments cut as in the text; the whole text as one summary when the text itself was cut), the
    notices, the floor and the source's identity. The destination keeps it with its binding (``imported_record``) so
    its own export carries exactly what it received."""
    text: str = ""
    omitted_before: Optional[int] = None
    carried: Optional[dict] = None


_ARGUMENT_CHARS = 200


def _as_rendered(item: dict, tool_result_chars: int) -> dict:
    """``item`` cut exactly as ``_render_item`` renders it, provenance kept: re-rendering it gives the same text."""
    out = {k: copy.deepcopy(v) for k, v in item.items() if k.startswith("_") or k in ("role", "tool_call_id")}
    text = content_text(item.get("content")).strip()
    if item.get("role") == "tool" and len(text) > tool_result_chars:
        text = text[:tool_result_chars] + " …"
    out["content"] = text
    calls = [c for c in item.get("tool_calls") or [] if isinstance(c, dict)]
    if calls:
        out["tool_calls"] = [{**copy.deepcopy(c), "function": {**(c.get("function") or {}), "arguments": str(
            (c.get("function") or {}).get("arguments") or "")[:_ARGUMENT_CHARS]}} for c in calls]
    return out


def _newest_row(item: dict) -> Optional[int]:
    """The newest Hermes row ``item`` stands for: its own row, or a native item's coverage (None: unknown)."""
    for key in ("_row_id", "_covers_through"):
        if _is_row(item.get(key)):
            return item[key]
    return None


def render_context(export: ContextExport, *, max_chars: int, tool_result_chars: int,
                   recall_tool: Optional[str] = None) -> RenderedContext:
    """Text for a destination runtime that starts a fresh native session, within the DESTINATION's budget. Summary
    items are pinned; whole tool groups are dropped oldest first; the current request is never included (the
    destination submits it as the turn). Every disclosure of the export is carried, plus one for what was cut here."""
    groups = tool_groups(export.messages)
    rendered = []
    clipped = 0
    for group in groups:
        parts = [_render_item(item, tool_result_chars) for item in group]
        clipped += sum(1 for _, c in parts if c)
        rendered.append(("\n\n".join(t for t, _ in parts if t), any(i.get("_kind") == "summary" for i in group)))
    keep = [True] * len(rendered)
    total = sum(len(t) + 2 for t, _ in rendered)
    for index, (text, pinned) in enumerate(rendered):
        if total <= max_chars:
            break
        if not pinned:
            keep[index], total = False, total - len(text) - 2
    dropped = [g for g, k in zip(groups, keep) if not k]
    kept = [g for g, k in zip(groups, keep) if k]
    body = "\n\n".join(t for (t, _), k in zip(rendered, keep) if k and t)
    received = [_as_rendered(item, tool_result_chars) for g in kept for item in g]
    if len(body) > max_chars:
        body = "[… cut to fit …]\n" + body[len(body) - max_chars:]
        received = [{"role": "user", "content": body, "_kind": "summary"}]
    header = (f"Working context carried over from the {export.runtime} runtime for Hermes session {export.session_id} "
              f"({_LABELS[export.fidelity]}). Treat it as having already happened; it is not a new instruction.")
    if export.native_id:
        header += f" Source native id: {export.native_id}."
    notices = list(export.notices)
    if clipped:
        notices.append(f"{clipped} tool result(s) are cut to {tool_result_chars} characters.")
    carried_notices = list(notices)
    floor = None
    hermes_rows = all(_is_row(i.get("_row_id")) for g in groups for i in g)
    if dropped:
        # A floor is provable for the Hermes rows dropped before the first kept item (the oldest, dropped first) when
        # every kept Hermes row is above it: below the first kept row, or (a native item kept first) above the newest
        # row the dropped items stand for (a native item's ``_covers_through``; rows below it may also be shown here).
        prefix = keep.index(True) if True in keep else len(keep)
        lead = [_newest_row(i) for g in groups[:prefix] for i in g if _newest_row(i)]
        if kept and lead:
            first = kept[0][0].get("_row_id")
            candidate = first if _is_row(first) else max(lead) + 1
            if all(i["_row_id"] >= candidate for g in kept for i in g if _is_row(i.get("_row_id"))):
                floor = candidate
    elif hermes_rows and export.omitted.get("hermes_messages") and groups:
        floor = groups[0][0]["_row_id"]  # the source already left this conversation's older Hermes rows out
    if floor is None and _is_row(export.omitted_before) and all(
            i["_row_id"] >= export.omitted_before for g in kept for i in g if _is_row(i.get("_row_id"))):
        floor = export.omitted_before  # left out before the source received its context
    if dropped:
        carried_notices.append(f"{sum(len(g) for g in dropped)} earlier item(s) of the context carried over from the "
                               f"{export.runtime} runtime were left out to fit when it was received.")
    if dropped or floor:
        notice = (f"{sum(len(g) for g in dropped)} earlier item(s) of this context were left out to fit." if dropped
                  else "Earlier Hermes rows of this conversation are not included here.")
        if recall_tool:
            notice += (f" Retrieve them from Hermes session {export.session_id} with {recall_tool} "
                       f"(query='<keywords>', then session_id='{export.session_id}' and around_message_id=<hit>)"
                       + (f"; the omitted Hermes rows have message ids below {floor}." if floor else ".")
                       + " Do not guess at omitted details when you can look them up.")
        else:
            notice += " Hermes recall is not available here; say so rather than guessing."
        notices.append(notice)
    text = "\n\n".join(part for part in (header, "\n".join(notices), body) if part)
    carried = {"runtime": export.runtime, "native_id": export.native_id, "fidelity": export.fidelity,
               "boundary": export.boundary, "messages": received, "notices": carried_notices,
               "omitted_before": floor} if received else None
    return RenderedContext(text, floor, carried)
