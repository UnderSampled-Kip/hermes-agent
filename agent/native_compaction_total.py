"""The conversation's native compaction count (/context "Compactions so far"), across runtimes and native sessions.

A native runtime records its own committed compactions (automatic and manual alike) in its vendor history of one
native session (``NativeRuntime.compaction_boundaries``). A conversation outlives those sessions: a runtime switch
leaves the previous runtime's binding behind, a runtime replaces its session (a Codex thread seeded after turns it
missed), and Hermes may continue the conversation in a compression child session. The total counts every native
session the conversation has bound, once each, keyed by ``(runtime, native id)``:

- the session each runtime has bound, on every session of the compression lineage, read from the vendor record;
- the sessions a runtime replaced or cleared: ``NativeHost.binding_patch`` keeps their count, read just before the
  binding moved, in ``_native_compactions`` on the session row (``with_retired_native_session``).

Only runtimes naming ``NativeRuntime.native_session_key`` take part; one naming none counts its bound session only.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# model_config key: [{"runtime": name, "native_id": id, "count": n}] of native sessions the conversation no longer binds.
RETIRED_KEY = "_native_compactions"


def _count_of(found: Any) -> Optional[int]:
    if isinstance(found, tuple) and len(found) == 2 and type(found[0]) is int and found[0] >= 0:
        return found[0]
    return None


def _read(runtime: Any, host: Any) -> Optional[tuple[int, str]]:
    """The runtime's ``compaction_boundaries`` through ``host``, or None (none recorded, or the read failed)."""
    try:
        found = runtime.compaction_boundaries(host)
    except Exception:
        logger.debug("%s compaction boundary read failed", runtime.name, exc_info=True)
        return None
    return found if _count_of(found) is not None else None


def _retired(value: Any) -> list[dict]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, dict) and isinstance(entry.get("runtime"), str)
            and isinstance(entry.get("native_id"), str) and type(entry.get("count")) is int and entry["count"] >= 0]


def with_retired_native_session(host: Any, db: Any, values: dict[str, Any]) -> dict[str, Any]:
    """``values`` (a binding patch of ``host``'s runtime) plus, when they move its ``native_session_key`` off a bound
    native session, that session's compaction count, kept in the same write. A count that cannot be read keeps nothing
    (the session recorded no compaction, or its record is gone) and never blocks the binding write."""
    runtime = host._runtime
    key = getattr(runtime, "native_session_key", "")
    if not key or key not in values:
        return values
    try:
        bound = host.binding_get(key)
        if not isinstance(bound, str) or not bound or bound == values[key]:
            return values
        count = _count_of(_read(runtime, host))  # the binding still names ``bound``
        if count is None:
            return values
        kept = _retired(db.sessions.get_model_config_value(host.session_id, RETIRED_KEY))
        previous = [e["count"] for e in kept if (e["runtime"], e["native_id"]) == (runtime.name, bound)]
        kept = [e for e in kept if (e["runtime"], e["native_id"]) != (runtime.name, bound)]
        kept.append({"runtime": runtime.name, "native_id": bound, "count": max([count, *previous])})
        return {**values, RETIRED_KEY: kept}
    except Exception:
        logger.debug("%s retired native session count was not kept", runtime.name, exc_info=True)
        return values


class _BoundSession:
    """One Hermes session row as a read-only status subject: what a runtime's ``compaction_boundaries`` reads through
    ``NativeHost`` (its ``session_id`` and bindings it can only read)."""

    def __init__(self, session_id: str, db: Any) -> None:
        from agent.native_runtime_host import _ReadOnlyBindings
        self.session_id, self._session_db = session_id, _ReadOnlyBindings(db)


def _lineage(db: Any, session_id: str) -> list[str]:
    try:
        found = db.lineage.lineage(session_id)
    except Exception:
        logger.debug("compression lineage read failed for %s", session_id, exc_info=True)
        return [session_id]
    return [sid for sid in found if isinstance(sid, str) and sid] or [session_id]


def conversation_compactions(agent: Any, runtime: Any) -> Optional[tuple[int, str]]:
    """``(count, provenance)`` of the conversation ``agent`` serves on ``runtime`` (see the module docstring); None
    when nothing records a compaction count. Read-only; may read vendor files: call off the event loop."""
    from agent.agent_runtime import external_runtimes
    from agent.native_runtime_host import NativeHost, NativeRuntime

    host = NativeHost(agent, runtime)
    own = _read(runtime, host)
    db = host._db()
    if not runtime.native_session_key or db is None:
        return own
    keyed = [runtime] + [r for r in external_runtimes() if isinstance(r, NativeRuntime) and r.native_session_key
                         and r.name != runtime.name]
    seen: set[tuple[str, str]] = set()
    parts: list[tuple[int, str]] = []
    if own is not None:
        seen.add((runtime.name, host.binding_get(runtime.native_session_key)))
        parts.append(own)
    lineage = _lineage(db, host.session_id)
    for session_id in lineage:
        for other in keyed:
            native_id = db.sessions.get_model_config_value(session_id, other.native_session_key)
            if not isinstance(native_id, str) or not native_id or (other.name, native_id) in seen:
                continue
            found = _read(other, NativeHost(_BoundSession(session_id, db), other))
            if found is not None:
                seen.add((other.name, native_id))
                parts.append(found)
    for session_id in lineage:
        for entry in _retired(db.sessions.get_model_config_value(session_id, RETIRED_KEY)):
            if (entry["runtime"], entry["native_id"]) not in seen:
                seen.add((entry["runtime"], entry["native_id"]))
                parts.append((entry["count"], f"{entry['runtime']} session {entry['native_id'][:8]} (replaced)"))
    if not parts:
        return None
    return sum(count for count, _ in parts), "; ".join(source for _, source in parts)
