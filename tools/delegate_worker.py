"""Workers: every delegated child is a resumable conversation with a model route.

There are no modes. A spawn opens a worker, its turn runs through the ordinary batch path, and a final parks it: the row is
``draining`` and the child stays live while its work runs, closes when that ends, and the worker is ``idle``: no process,
no thread, no timer. A one-shot is a worker nobody continues. ``action='message'`` steers a running worker, runs a draining
one's next turn on the same live child, or an idle one's on a child rebuilt from this row, its own session and its native
binding, so the same native conversation carries on with only the new message.

The conversation lives in the child's ``sessions`` row; ``delegation_workers`` holds what it takes to rebuild and
address it, never a credential: the route is resolved again from live config, and a route that no longer reaches the
endpoint the conversation ran on moves it there, as ``/model`` moves a session. Results and signals travel the
async-delegation ledger, so a wake has one delivery path, with its claim, acknowledgement and restart replay. States:
``running`` (a turn owned by a live process), ``draining``, ``idle``, ``closed``. A turn a dead process owned ends ``idle`` with outcome ``lost``, never
``completed``; a dead process's draining work is named to the controller and to the next turn.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

from persistence.sqlite.conversation._store.sql_common import _non_continuation_child_sql, _sql_session_last_active
from tools.registry import tool_error

logger = logging.getLogger("agent.subagents.spawn")  # log-record parity with the origin module

MAX_MESSAGE_CHARS = 20_000
_SUMMARY_CHARS = 600
_MAIL_KEPT = 20
_MAIL_PREVIEW_CHARS = 200
_LISTED = 20
_LIST_SCANNED = 200
_RETENTION_SECONDS = 30 * 24 * 3600.0
_WOKEN_NOTE = "[host note: this is not from your controller: your own workers reported, so you were woken to read it.]"
# A delegated child's continuation inherits the _delegate_from naming its parent, so the stock chain walk (which skips
# every delegated row) stops at the first segment. Only a marker naming the immediate parent is a new delegation.
_NEXT_SEGMENT_SQL = (
    "SELECT child.id FROM sessions parent JOIN sessions child ON child.parent_session_id = parent.id "
    "WHERE parent.id = ? AND parent.end_reason = 'compression' " + _non_continuation_child_sql("child.", "parent.id")
    + " ORDER BY CASE WHEN child.end_reason = 'compression' THEN 0 WHEN child.ended_at IS NULL THEN 1 ELSE 2 END, "
    + _sql_session_last_active("child") + " DESC, child.started_at DESC, child.id DESC LIMIT 1"
)

# What the last turn left behind, as the next turn's first line. The child hears what happened to it: nothing else
# tells it that its turn was cut, and it would otherwise answer as if its work were still in place.
_RESUME_NOTES = {
    "lost": "[host note: your previous turn was lost when its process ended; check what it actually did before relying on it.]",
    "interrupted": "[host note: your previous turn was interrupted before it finished.]",
    "failed": "[host note: your previous turn failed: {error}]",
    "pending_work": "[host note: your background work stopped when its process ended: {pending}.]",
}


@dataclass(frozen=True)
class Worker:
    worker_id: str
    owner_session_id: str
    session_id: str
    state: str
    turn: int
    outcome: Optional[str]
    summary: Optional[str]
    transcript: Optional[str]
    spec: dict[str, Any]
    mail: list[dict[str, Any]]
    owner_pid: Optional[int]
    owner_started_at: Optional[float]

    def public(self) -> dict[str, Any]:
        goal = str(self.spec.get("goal") or "")
        return {"subagent_id": self.worker_id, "state": self.state, "turn": self.turn, "outcome": self.outcome,
                "goal": goal[:120], "route": self.spec.get("route_label"), "summary": self.summary,
                "transcript": self.transcript, "mail": self.mail[-5:],
                **({"pending": self.spec.get("pending") or []} if self.state == "draining" else {})}


_COLUMNS = ("worker_id, owner_session_id, session_id, state, turn, outcome, summary, transcript, spec_json, mail_json, "
            "owner_pid, owner_started_at")


def _worker(row: Any) -> Worker:
    return Worker(*row[:8], json.loads(row[8] or "{}"), json.loads(row[9] or "[]"), row[10], row[11])


# The worker table lives in the profile's state.db beside the async-delegation ledger. Upstream's storage interface
# has no repository for it yet, so this module keeps its own connection (as the ledger did before that interface): the
# store's writer owns the file's journal mode, and this table is created here, never by the store's schema.
_DB_LOCK = threading.Lock()
_WORKERS_DDL = """
CREATE TABLE IF NOT EXISTS delegation_workers (
    worker_id TEXT PRIMARY KEY,
    owner_session_id TEXT NOT NULL,
    controller_worker TEXT,
    session_id TEXT NOT NULL,
    state TEXT NOT NULL,
    turn INTEGER NOT NULL DEFAULT 1,
    outcome TEXT,
    summary TEXT,
    transcript TEXT,
    spec_json TEXT NOT NULL,
    mail_json TEXT NOT NULL DEFAULT '[]',
    owner_pid INTEGER,
    owner_started_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_delegation_workers_owner ON delegation_workers(owner_session_id, state);
CREATE INDEX IF NOT EXISTS idx_delegation_workers_controller ON delegation_workers(controller_worker, state);
"""


def _connect(row_factory: Any = None):
    from agent.runtime_session_store import WorkerPersistenceError, is_worker_process
    if is_worker_process():
        raise WorkerPersistenceError('worker_delegation_ledger_unavailable')
    from hermes_cli.sqlite_util import open_db
    from hermes_constants import mkdir_under_hermes_home
    from persistence.sqlite._holder import _secure_state_db_files
    from persistence_assembly import profile_scope

    path = profile_scope().profile_dir / "state.db"
    mkdir_under_hermes_home(path.parent)  # a late writer must not resurrect a removed named profile
    _secure_state_db_files(path, create_main=True)
    # wal=False: the store's writer owns state.db's journal mode.
    conn = open_db(path, db_label="state.db (delegation_workers)", busy_timeout_ms=10_000, wal=False,
                   row_factory=row_factory, initialize=lambda c: c.executescript(_WORKERS_DDL))
    _secure_state_db_files(path)
    return conn


def _transaction(row_factory: Any = None):
    from hermes_cli.sqlite_util import transaction
    return transaction(_connect(row_factory))


def _write(sql: str, params: tuple) -> int:
    with _DB_LOCK, _transaction() as conn:
        return conn.execute(sql, params).rowcount


def _read(sql: str, params: tuple) -> list:
    with _DB_LOCK, _transaction() as conn:
        return conn.execute(sql, params).fetchall()


def get_worker(worker_id: str) -> Optional[Worker]:
    rows = _read(f"SELECT {_COLUMNS} FROM delegation_workers WHERE worker_id=?", (worker_id,))
    return _worker(rows[0]) if rows else None


def _process_stamp() -> tuple[int, Optional[float]]:
    from gateway.status import get_process_start_time
    return os.getpid(), get_process_start_time(os.getpid())


def _tracked(parent_agent: Any) -> bool:
    """A conversation with a real session row and a ledger of its own. A managed worker has neither: its children are
    joined in its turn and reserved through its owner."""
    from agent.runtime_session_store import RuntimeSessionStore, is_worker_process
    db, session_id = getattr(parent_agent, "_session_db", None), getattr(parent_agent, "session_id", None)
    # The agent's store is a storage interface handle now (no ``db_path``): any real, writable one tracks.
    return (isinstance(session_id, str) and bool(session_id) and db is not None
            and not getattr(db, "read_only", False) and not is_worker_process()
            and not isinstance(db, RuntimeSessionStore))


def _route_label(child: Any) -> Optional[str]:
    route = getattr(child, "_delegate_route", None)
    label = route.get("label") if isinstance(route, dict) else None
    return label or (str(getattr(child, "model", "") or "") or None)


def _transcript_of(child: Any) -> Optional[str]:
    path = getattr(child, "_live_transcript_path", None)
    return path if isinstance(path, str) else None


def open_workers(children: list[tuple], parent_agent: Any) -> None:
    """The workers of a built batch, written before anything runs: from here on a dead process leaves a row to reconcile."""
    if not _tracked(parent_agent):
        return
    now, (pid, started) = time.time(), _process_stamp()
    owner = str(parent_agent.session_id)
    with _DB_LOCK, _transaction() as conn:
        for _index, _task, child in children:
            worker_id, spec = getattr(child, "_subagent_id", None), getattr(child, "_delegate_resume", None)
            if not (isinstance(worker_id, str) and worker_id and isinstance(spec, dict)):
                continue
            child._delegate_worker_id, child._delegate_worker_turn, child._delegate_owner_session = worker_id, 1, owner
            conn.execute(
                f"INSERT OR REPLACE INTO delegation_workers ({_COLUMNS}, controller_worker, created_at, updated_at) "
                "VALUES (?, ?, ?, 'running', 1, NULL, NULL, ?, ?, '[]', ?, ?, ?, ?, ?)",
                (worker_id, owner, str(child.session_id), _transcript_of(child),
                 json.dumps({**{k: v for k, v in spec.items() if k != "route"}, "route_label": _route_label(child)}),
                 pid, started, worker_id_of(parent_agent), now, now))
    _prune()


def _prune() -> None:
    cutoff = time.time() - _RETENTION_SECONDS
    _write("DELETE FROM delegation_workers WHERE state NOT IN ('running', 'draining') AND updated_at < ?", (cutoff,))


def _outcome(entry: dict[str, Any]) -> str:
    return {"completed": "final", "interrupted": "interrupted"}.get(entry.get("status"), "failed")


@dataclass(eq=False)
class _Parked:
    """A worker whose final went out and whose child stays live. Holds the child: nothing else may, once it left the
    registry."""
    child: Any
    parent_agent: Any
    close: Callable[[], None]
    unread: bool = False  # its last turn ended with text it never read, on its way round again
    session_closed: bool = False
    closing: bool = False


_parked: dict[str, _Parked] = {}  # worker id -> its parked child; the lock also spans the row's state change
_parked_lock = threading.RLock()
_held_ends: list[tuple[set[str], Callable[[], None]]] = []  # workers still holding a finished unit open, and its end
_stopping = False


def process_stopping() -> None:
    """A graceful stop ends what draining workers run, and nobody can be told now. Their rows stay as they are, so the
    next boot reports that work as it would after a crash."""
    global _stopping
    _stopping = True


def park(child: Any, parent_agent: Any, close: Callable[[], None], *, unread: bool = False) -> None:
    """The final went out. Never blocks: with nothing running the child closes now, otherwise when its work ends, its
    own workers' included. A silence is reported to the controller, in its turn or through its mailbox."""
    from agent.agent_runtime import SessionRef, release
    from tools.delegate_mail import post
    report_to = SessionRef(parent_agent, start_turn=lambda text, _external: post(child, text, about="silent"))
    worker_id = worker_id_of(child)
    if worker_id is None:
        release(child, report_to=report_to, on_closed=close)
        return
    entry = _Parked(child, parent_agent, close, unread=unread)
    with _parked_lock:
        _parked[worker_id] = entry

    def session_closed() -> None:
        entry.session_closed = True
        _close_if_done(worker_id, entry)
    release(child, report_to=report_to, on_closed=session_closed)


def after_workers_close(worker_ids: Optional[list[str]], end: Callable[[], None]) -> None:
    """``end`` once none of these workers has a live child: now, unless a final parked one. It holds through the worker's
    later turns, because work launched in this one keeps asking as this one."""
    with _parked_lock:
        held = {worker_id for worker_id in worker_ids or () if worker_id in _parked}
        if held:
            _held_ends.append((held, end))
    if not held:
        end()


def child_closed(child: Any) -> None:
    """This worker's child is gone: the unit ends it was holding, as far as it alone was holding them."""
    worker_id = worker_id_of(child)
    with _parked_lock:
        for held, _end in _held_ends:
            held.discard(worker_id)
        done = [end for held, end in _held_ends if not held]
        _held_ends[:] = [item for item in _held_ends if item[0]]
    for end in done:
        end()


def root_session(session_id: str) -> str:
    """The conversation at the top of this session's workers; the session itself when no worker runs it."""
    rows = _read("SELECT owner_session_id FROM delegation_workers WHERE session_id=?", (session_id,))
    return root_session(rows[0][0]) if rows else session_id


def _controlled(worker_id: str) -> list[str]:
    """Its own workers that still have work, or a parked child that could yet speak to it."""
    return [row[0] for row in _read("SELECT worker_id FROM delegation_workers WHERE controller_worker=? "
                                    "AND state IN ('running', 'draining')", (worker_id,))]


def _awaits_final(session_id: str) -> bool:
    return bool(_read("SELECT 1 FROM async_delegations WHERE parent_session_id=? AND delivery_state='pending' LIMIT 1",
                      (session_id,)))


def _close_if_done(worker_id: str, entry: _Parked) -> None:
    """Close the child and only then free the row: only now may a reply start the next writer. A worker that controls
    others stays for them: their finals wake this same child."""
    with _parked_lock:
        if (_parked.get(worker_id) is not entry or not entry.session_closed or entry.closing or entry.unread
                or _controlled(worker_id) or _awaits_final(str(entry.child.session_id))):
            return
        entry.closing = True
    entry.child._delegate_closed = True
    entry.close()
    child_closed(entry.child)
    with _parked_lock:
        del _parked[worker_id]
        if _stopping:
            return
        _write("UPDATE delegation_workers SET state='idle', owner_pid=NULL, owner_started_at=NULL, updated_at=? "
               "WHERE worker_id=? AND state='draining'", (time.time(), worker_id))
    _recheck_controller(worker_id)


def _recheck_controller(worker_id: str) -> None:
    """A worker that stopped running may be the last thing its parked controller was staying for."""
    rows = _read("SELECT controller_worker FROM delegation_workers WHERE worker_id=?", (worker_id,))
    controller = rows[0][0] if rows else None
    with _parked_lock:
        entry = _parked.get(controller) if controller else None
    if entry is not None:
        _close_if_done(controller, entry)


def live_agent(worker_id: str) -> Any:
    """The worker's agent in this process, running or parked; None when it has no process."""
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    with _active_subagents_lock:
        record = _active_subagents.get(worker_id)
    with _parked_lock:
        entry = _parked.get(worker_id)
    return record.get("agent") if record else entry.child if entry else None


def controller_ref(worker_id: str) -> Any:
    """Where a message to this worker goes: its running turn, else a new turn on its live child."""
    from agent.agent_runtime import SessionRef
    return SessionRef(live_agent(worker_id), start_turn=lambda text, _external: _wake(worker_id, text))


def next_controller(worker_id: str) -> Optional[tuple[Optional[str]]]:
    """After a missed delivery: None while the worker can still take it, or ``(whoever controls it,)``, whose own entry
    may be None for a controller at the root."""
    worker = get_worker(worker_id)
    if worker is not None and worker.state in ("running", "draining"):
        return None
    rows = _read("SELECT controller_worker FROM delegation_workers WHERE worker_id=?", (worker_id,))
    return (rows[0][0] if rows else None,)


def _wake(worker_id: str, text: str) -> bool:
    """A new turn on a parked child for what its own workers said. On its own thread: a capacity fallback runs a turn
    inline, and a surface's tick must not wait for that."""
    from agent.memory_provider import spawn_context_thread
    worker = get_worker(worker_id)
    with _parked_lock:
        entry = _parked.get(worker_id)
    if worker is None or entry is None:
        return False
    text = f"{_WOKEN_NOTE}\n\n{text}"
    mail = _append_mail(worker, {**_mail_item(worker.turn + 1, text, "queued"), "resume": True})
    won, taken = _claim(worker, mail)
    if not won:
        return False

    def turn() -> None:
        try:
            _continue_live(worker, taken, text, taken.parent_agent, True)
        except Exception:
            logger.warning("waking worker %s failed", worker_id, exc_info=True)
            _release(worker, mail, taken)
    spawn_context_thread(turn, name=f"worker-wake-{worker_id}").start()  # the tick delivers in the worker's own context
    return True


def _settled_mail(mail: list[dict[str, Any]], turn: int, missed: Any) -> list[dict[str, Any]]:
    """Text the runtime still held comes back in ``missed_steer``; whatever a finished turn no longer holds, it took. A
    message that was to start this turn and never reached it (``resume`` still set) was never taken."""
    missed_text = missed if isinstance(missed, str) else ""
    for item in mail:
        if item["fate"] == "queued" and item["turn"] <= turn:
            held = item.pop("text", "") in missed_text and missed_text
            item["fate"] = "missed" if held or item.pop("resume", False) else "delivered"
    return mail


def worker_id_of(child: Any) -> Optional[str]:
    """The worker this child is a turn of; None for a child with no durable row."""
    worker_id = getattr(child, "_delegate_worker_id", None)
    return worker_id if isinstance(worker_id, str) else None


def settle_worker(child: Any, entry: dict[str, Any]) -> None:
    """The turn is over and its child closed or parked: only now may a reply start the next writer. Stamps the entry
    with what the parent needs to reply. A child a timed-out worker thread still owns settles when that thread lets go."""
    from tools.delegate_mail import go_around
    worker_id = worker_id_of(child)
    if not worker_id:
        return
    entry.update(subagent_id=worker_id)
    unread = entry.pop("pending_external", None)
    if unread:
        go_around(child, unread)
    unwinding = getattr(child, "_delegate_unwinding", None)
    if unwinding is not None and not unwinding.done():
        unwinding.add_done_callback(lambda _done: _record_settled(child, entry))
        return
    _record_settled(child, entry)


def _record_settled(child: Any, entry: dict[str, Any]) -> None:
    from agent.subagents.child_run import _str_or_none  # the cwd a resume reads back is a path string or nothing
    from agent.agent_runtime import pending_runtime_work
    worker_id = child._delegate_worker_id
    summary = str(entry.get("summary") or entry.get("error") or "")
    with _parked_lock, _DB_LOCK, _transaction() as conn:
        settled = "draining" if worker_id in _parked else "idle"
        row = conn.execute("SELECT spec_json, mail_json, turn FROM delegation_workers WHERE worker_id=?", (worker_id,)).fetchone()
        if row is None:
            return
        spec, mail, turn = json.loads(row[0]), json.loads(row[1]), row[2]
        spec.update(error=str(entry.get("error") or "")[:300], pending=list(pending_runtime_work(child)),
                    mail_route=getattr(child, "_delegate_mail_route", None),
                    cwd=_str_or_none(getattr(child, "_delegate_last_cwd", None)) or spec.get("cwd"),
                    worktree=(entry.get("worktree") or {}).get("path") or None)
        conn.execute(
            "UPDATE delegation_workers SET state=CASE state WHEN 'closed' THEN 'closed' ELSE ? END, outcome=?, summary=?, "
            "spec_json=?, mail_json=?, transcript=COALESCE(?, transcript), updated_at=? "
            "WHERE worker_id=? AND turn=?",  # a turn long since reported lost never overwrites the one after it
            (settled, _outcome(entry), summary[:_SUMMARY_CHARS], json.dumps(spec),
             json.dumps(_settled_mail(mail, turn, entry.get("missed_steer"))),
             _transcript_of(child), time.time(), worker_id, child._delegate_worker_turn))
    if settled == "idle":
        _recheck_controller(worker_id)


def _stop_survivor(worker: Worker) -> bool:
    """The dead process's native writer can outlive it. False when one may still be running this worker's session."""
    from agent.agent_runtime import external_runtimes
    from persistence_assembly import open_persistence, profile_scope
    try:
        with open_persistence(profile_scope()) as store:
            session_id = _compression_tip(worker.session_id) or worker.session_id
            binding = lambda key: store.sessions.get_model_config_value(session_id, key)
            return all([runtime.stop_surviving_writer(binding) for runtime in external_runtimes()])
    except Exception:  # one worker's check must not end the ledger's recovery; its next turn looks again
        logger.warning("worker %s: could not check for a surviving writer", worker.worker_id, exc_info=True)
        return False


def reconcile_workers(alive: Any) -> int:
    """A ``running`` worker whose owner process is gone: its turn is lost, its conversation is not. A ``draining`` one's
    final stands, but its work died with that process, and nobody else can tell its controller. Called from the ledger's
    recovery, under no lock."""
    from tools.delegate_mail import post_on
    rows = _read(f"SELECT {_COLUMNS} FROM delegation_workers WHERE state IN ('running', 'draining')", ())
    lost = 0
    for worker in map(_worker, rows):
        if alive(worker.owner_pid, worker.owner_started_at):
            continue
        stopped = _stop_survivor(worker)
        for item in worker.mail:
            if item["fate"] == "queued":
                item["fate"] = "missed"
        pending = worker.spec.get("pending") or []
        outcome = "lost" if worker.state == "running" else "pending_work" if pending else worker.outcome
        changed = _write(
            "UPDATE delegation_workers SET state='idle', outcome=?, mail_json=?, owner_pid=NULL, owner_started_at=NULL, "
            "updated_at=? WHERE worker_id=? AND state=? AND turn=?",
            (outcome, json.dumps(worker.mail), time.time(), worker.worker_id, worker.state, worker.turn))
        lost += changed
        if changed and worker.state == "draining" and pending:
            fate = "stopped when its process ended" if stopped else "lost its process and may still be running"
            post_on(worker.spec.get("mail_route"), worker.worker_id,
                    f"Its background work {fate}: {', '.join(pending)}.", "lost")
    return lost


def _claim(worker: Worker, mail: list[dict[str, Any]]) -> tuple[bool, Optional[_Parked]]:
    """Exactly one caller, in any process, starts the next turn: the row is the writer lock of the native session. The
    winner of a draining worker also takes its live child, so nothing can rebuild a second writer beside it."""
    pid, started = _process_stamp()
    with _parked_lock:
        entry = _parked.get(worker.worker_id)
        if entry is not None and entry.closing:
            return False, None
        won = _write(
            "UPDATE delegation_workers SET state='running', turn=turn+1, mail_json=?, owner_pid=?, owner_started_at=?, updated_at=? "
            "WHERE worker_id=? AND state=? AND turn=?",
            (json.dumps(mail), pid, started, time.time(), worker.worker_id, worker.state, worker.turn)) == 1
        if won and entry is not None:
            del _parked[worker.worker_id]
            entry.unread = False
    return won, entry if won else None


def _release(worker: Worker, mail: list[dict[str, Any]], entry: Optional[_Parked]) -> None:
    """Refused before anything ran: the worker is exactly as it was, and the message is reported missed."""
    for item in mail:
        if item["fate"] == "queued" and item["turn"] > worker.turn:
            item["fate"] = "missed"
    with _parked_lock:
        if entry is not None:
            _parked[worker.worker_id] = entry
        _write("UPDATE delegation_workers SET state=?, turn=?, mail_json=?, updated_at=? WHERE worker_id=?",
               (worker.state, worker.turn, json.dumps(mail), time.time(), worker.worker_id))
    if entry is not None:
        _close_if_done(worker.worker_id, entry)


def _mail_item(turn: int, text: str, fate: str) -> dict[str, Any]:
    item = {"id": f"m-{time.time_ns():x}", "turn": turn, "preview": text[:_MAIL_PREVIEW_CHARS], "fate": fate}
    return {**item, "text": text} if fate == "queued" else item


def _append_mail(worker: Worker, item: dict[str, Any]) -> list[dict[str, Any]]:
    return [*worker.mail, item][-_MAIL_KEPT:]


def mark_turn_started(child: Any) -> None:
    """The turn's first message is in the child's hands."""
    worker_id = worker_id_of(child)
    worker = get_worker(worker_id) if worker_id else None
    if worker is None or not any(item["fate"] == "queued" for item in worker.mail):
        return
    for item in worker.mail:
        if item["fate"] == "queued" and item["turn"] == worker.turn and item.pop("resume", False):
            item["fate"] = "delivered"
            item.pop("text", None)
    _write("UPDATE delegation_workers SET mail_json=? WHERE worker_id=?", (json.dumps(worker.mail), worker_id))


def _owned(worker: Worker, parent_agent: Any) -> bool:
    from agent.subagents.registry import _owns_subagent_record
    return _owns_subagent_record({"owner_agent_session_id": worker.owner_session_id}, parent_agent)


def _ownable(worker_id: str, parent_agent: Any) -> Optional[Worker]:
    worker = get_worker(worker_id) if worker_id else None
    return worker if worker is not None and _owned(worker, parent_agent) else None


def owned_workers(parent_agent: Any) -> list[dict[str, Any]]:
    """This conversation's open workers, newest first, bounded. Follows compression lineage on the owner's side."""
    if not _tracked(parent_agent):
        return []
    rows = _read(f"SELECT {_COLUMNS} FROM delegation_workers WHERE state != 'closed' ORDER BY updated_at DESC LIMIT ?",
                 (_LIST_SCANNED,))
    views = []
    for worker in map(_worker, rows):
        if _owned(worker, parent_agent):
            views.append(worker.public())
            if len(views) == _LISTED:
                break
    return views


def _resume_message(worker: Worker, text: str) -> str:
    note = _RESUME_NOTES.get(worker.outcome or "")
    if note is None:
        return text
    return note.format(error=worker.spec.get("error") or "unknown",
                       pending=", ".join(worker.spec.get("pending") or []) or "unknown") + "\n\n" + text


def _resolve_route(spec: dict[str, Any], parent_agent: Any) -> tuple[Any, Optional[str]]:
    """The worker's route as live config answers it today, from the same task parameters it was spawned with."""
    from agent.subagents.routes import resolve_task_routes
    from agent.subagents.config import _load_config
    routes, err = resolve_task_routes([{"goal": spec["goal"], **(spec.get("route_params") or {})}], _load_config(), parent_agent)
    if err:
        return None, err
    return (None, routes[0].error) if routes[0].error else (routes[0], None)


def _compression_tip(session_id: str) -> Optional[str]:
    """The segment a worker's conversation continues from, None when that one is missing: an older one would silently
    lose work."""
    import sqlite3
    from persistence.sqlite.conversation._store.compression import _walk_compression_chain

    with _DB_LOCK, _transaction(sqlite3.Row) as conn:
        tip = _walk_compression_chain(session_id, lambda current: conn.execute(_NEXT_SEGMENT_SQL, (current,)).fetchone())[-1]
        row = conn.execute("SELECT end_reason FROM sessions WHERE id = ?", (tip,)).fetchone()
        return None if row is None or row["end_reason"] == "compression" else tip


def _continue_live(worker: Worker, entry: _Parked, text: str, parent_agent: Any, background: bool) -> str:
    """The next turn on the child that is still here, and its session if that is still open: the turn takes it back from
    its release. The batch it last ran on keeps its origin and its live transcript."""
    from persistence.conversation.messages import ConversationRequest
    from persistence_assembly import open_persistence, profile_scope
    from agent.subagents.child_run import _attach_child
    from agent.subagents.batch import _run_batch
    child, batch = entry.child, entry.child._delegate_batch
    with open_persistence(profile_scope()) as store:
        child._delegate_history = [m.as_openai_message() for m in store.messages.read_conversation(
            str(child.session_id), ConversationRequest(repair_alternation=True))]
    child._delegate_worker_turn = worker.turn + 1
    task = {"goal": _resume_message(worker, text)}
    index = next(i for i, _task, built in batch.children if built is child)
    _attach_child(parent_agent, child)
    return _run_batch(replace(
        batch, task_list=[task], children=[(0, task, child)], parent_agent=parent_agent, live_deleg_id=None,
        live_writers=batch.live_writers[index:index + 1], live_paths=batch.live_paths[index:index + 1],
        group=None, unit_id=None, refused=[], overall_start=time.monotonic()), background)


def _start_turn(worker: Worker, text: str, parent_agent: Any, background: bool) -> tuple[Optional[str], Optional[str]]:
    """Rebuild the child on its own session and native binding and dispatch ``text`` as a one-task batch, so delivery,
    the stale monitor, transcripts and recovery are the spawn path's. ``(tool result, None)`` or ``(None, refusal)``."""
    from agent.subagents.config import _get_max_iterations
    from agent.subagents.spawn import (
        _build_children, _get_max_concurrent_children, _oneshot_spawn_budget, _parent_live_home,
    )
    from agent.subagents.config import _load_config
    from agent.subagents.batch import _Batch, _capture_origin, _run_batch
    from agent.subagents.live_log import create_live_transcripts
    from persistence.conversation.messages import ConversationRequest
    from persistence_assembly import open_persistence, profile_scope

    spec = worker.spec
    route, err = _resolve_route(spec, parent_agent)
    if err:
        return None, err
    with open_persistence(profile_scope()) as store:  # never the parent's own handle: a gateway wraps it async
        session_id = _compression_tip(worker.session_id)
        history = ([m.as_openai_message() for m in store.messages.read_conversation(
            session_id, ConversationRequest(repair_alternation=True))] if session_id else None)
        if not history:
            return None, f"Worker '{worker.worker_id}' has no saved transcript to continue from."
        err = _oneshot_spawn_budget(parent_agent, 1)
        if err:
            return None, err
        task_list = [{"goal": _resume_message(worker, text)}]
        live_home = _parent_live_home(parent_agent)
        live_id, writers, paths = create_live_transcripts(
            task_list, None, model=spec.get("model"), provider=route.creds.get("provider"), home=live_home)
        origin = _capture_origin()  # before the build: child construction clobbers the session-id binding
        children, err = _build_children(
            [{"goal": spec["goal"], "context": spec.get("context")}], [None], [route], top_role=spec.get("role") or "leaf",
            max_iterations=_get_max_iterations(), parent_agent=parent_agent,
            live_deleg_id=live_id, live_writers=writers,
            rebuild=[{"toolsets": spec.get("toolsets") or None, "worker_model": spec.get("model"),
                      "subagent_id": worker.worker_id, "session_id": session_id,
                      "expect_endpoint": tuple(spec["endpoint"]) if spec.get("endpoint") else None}])
        if err:
            return None, err
        child = children[0][2]
        moved = getattr(child, "_delegate_route_moved", None)
        # The runtime it leaves never sees this session again: a writer it left behind must be gone, not orphaned.
        if moved and not _stop_survivor(worker):
            from agent.subagents.child_run import _close_child, _detach_child
            _detach_child(parent_agent, child)
            _close_child(child, "Failed to close a moved worker's child")
            return None, (f"Worker '{worker.worker_id}' moved off provider '{moved[0]}', whose native session may still "
                          "be running it, so it cannot continue elsewhere yet.")
        store.sessions.reopen(session_id)  # its close() ended it; the rebuilt child's close() ends it again
        if moved:
            _record_move(worker, child, store, session_id)
    child._delegate_worker_id, child._delegate_worker_turn = worker.worker_id, worker.turn + 1
    child._delegate_owner_session = worker.owner_session_id
    child._delegate_history = history
    child._delegate_resume_cwd, child._delegate_resume_worktree = spec.get("cwd"), spec.get("worktree")
    if isinstance(writers, list) and writers and writers[0] is not None:
        _write("UPDATE delegation_workers SET transcript=? WHERE worker_id=?", (str(writers[0].path), worker.worker_id))
    batch = _Batch(task_list, [(0, task_list[0], child)], parent_agent, route.creds, None, spec.get("role") or "leaf",
                   _get_max_concurrent_children(), live_id, writers, paths, *origin, time.monotonic(), live_home=live_home)
    return _run_batch(batch, background), None


def _record_move(worker: Worker, child: Any, store: Any, session_id: str) -> None:
    """The session and the worker row now name the live route, so a later resume, the dashboard and the next comparison
    all see where the conversation runs. Neither holds a credential."""
    from agent.agent_runtime_helpers_switch import _persist_switch_billing_route
    store.sessions.update_model(session_id, child.model, provider=child.provider, base_url=child.base_url,
                                api_mode=getattr(child, "api_mode", None))
    _persist_switch_billing_route(child)
    resume = child._delegate_resume
    with _DB_LOCK, _transaction() as conn:
        row = conn.execute("SELECT spec_json FROM delegation_workers WHERE worker_id=?", (worker.worker_id,)).fetchone()
        if row is not None:
            spec = {**json.loads(row[0] or "{}"), "model": resume["model"], "endpoint": resume["endpoint"],
                    "route_label": _route_label(child)}
            conn.execute("UPDATE delegation_workers SET spec_json=? WHERE worker_id=?", (json.dumps(spec), worker.worker_id))


def _redirected(worker_id: str, text: str) -> Optional[str]:
    """Cut the model request in flight and go on from ``text``; a running tool is never cut (it yields, or the text
    waits for its result), and a runtime that owns its turn takes this as a steer. None when no live turn could take it."""
    from agent.subagents.registry import _active_subagents, _active_subagents_lock, _steer_pending
    with _active_subagents_lock:
        record = _active_subagents.get(worker_id)
    agent = record.get("agent") if record and record.get("accepting_steer") else None
    if agent is None or not agent.redirect(text):
        return None
    return "queued" if _steer_pending(agent) else "delivered"


def _missed(worker: Worker, text: str, note: str) -> dict[str, Any]:
    _write("UPDATE delegation_workers SET mail_json=? WHERE worker_id=?",
           (json.dumps(_append_mail(worker, _mail_item(worker.turn, text, "missed"))), worker.worker_id))
    return {"subagent_id": worker.worker_id, "fate": "missed", "turn": worker.turn, "note": note}


def _steer_running(worker: Worker, text: str, redirect: bool) -> dict[str, Any]:
    from agent.subagents.registry import _steer_fate
    fate = (_redirected(worker.worker_id, text) if redirect else None) or _steer_fate(worker.worker_id, text)
    if fate is None:
        return _missed(worker, text, "This turn cannot take a message right now (starting or finishing); resend after its "
                       "result arrives.")
    _write("UPDATE delegation_workers SET mail_json=? WHERE worker_id=?",
           (json.dumps(_append_mail(worker, _mail_item(worker.turn, text, fate))), worker.worker_id))
    note = ("Its running turn took the message." if fate == "delivered" else
            "Held for its next tool boundary; if the turn ends first, the result reports it as missed_steer.")
    return {"subagent_id": worker.worker_id, "fate": fate, "turn": worker.turn, "note": note}


def _message(worker_id: str, text: Optional[str], parent_agent: Any, background: bool, redirect: bool) -> str:
    text = (text or "").strip()
    if not text or len(text) > MAX_MESSAGE_CHARS:
        return tool_error(f"A non-empty message of at most {MAX_MESSAGE_CHARS} characters is required.")
    worker = _ownable(worker_id, parent_agent) if _tracked(parent_agent) else None
    if worker is None:  # a live child with no durable row (a managed worker's inline child) can still be steered
        from agent.subagents.registry import _handle_control_action
        return _handle_control_action("steer", worker_id, text, parent_agent)
    if worker.state == "closed":
        return tool_error(f"Worker '{worker_id}' is closed and cannot be resumed.")
    if worker.state == "running":
        return json.dumps(_steer_running(worker, text, redirect), ensure_ascii=False)
    from agent.subagents.registry import is_spawn_paused
    if is_spawn_paused():
        return tool_error("Delegation spawning is paused. Clear the pause via the TUI (`p` in /agents) or the "
                          "`delegation.pause` RPC before retrying.")
    item = {**_mail_item(worker.turn + 1, text, "queued"), "resume": True}
    mail = _append_mail(worker, item)
    won, entry = _claim(worker, mail)
    if not won:
        if get_worker(worker_id).state == "draining":  # its child is closing: a moment later it is idle
            return json.dumps(_missed(worker, text, "It is closing right now; resend in a moment."), ensure_ascii=False)
        # Another reply won: this one is an ordinary message to a running worker.
        return _message(worker_id, text, parent_agent, background, redirect)
    refusal = None
    try:
        if entry is not None:
            result = _continue_live(worker, entry, text, parent_agent, background)
        else:
            result, refusal = _start_turn(worker, text, parent_agent, background)
    except Exception as exc:
        logger.warning("delegate_task message to %s failed before dispatch", worker_id, exc_info=True)
        result, refusal = None, f"Could not resume worker '{worker_id}': {exc}"
    if result is None:
        _release(worker, mail, entry)
        return tool_error(f"{refusal} The message was NOT delivered; the worker is unchanged.")
    payload = json.loads(result)
    return json.dumps({**payload, "subagent_id": worker_id, "turn": worker.turn + 1, "fate": "queued", "started_turn": True,
                       "note": "This starts its next turn, on its own conversation; the result re-enters like any other."},
                      ensure_ascii=False)


def _stop_tree(worker_id: str) -> None:
    """Stop this worker and what it controls: a running turn at its next boundary; a draining worker's work reports
    itself stopped, and its child then closes as usual."""
    from agent.agent_runtime import stop_released
    from agent.subagents.registry import interrupt_subagent
    for below in _controlled(worker_id):
        _stop_tree(below)
    interrupt_subagent(worker_id)
    with _parked_lock:
        entry = _parked.get(worker_id)
    if entry is not None:
        stop_released(entry.child)


def _stop(worker_id: str, parent_agent: Any) -> str:
    worker = _ownable(worker_id, parent_agent) if _tracked(parent_agent) else None
    if worker is None or worker.state != "draining":
        if worker is not None:
            for below in _controlled(worker_id):
                _stop_tree(below)
        from agent.subagents.registry import _handle_control_action
        return _handle_control_action("stop", worker_id, None, parent_agent)
    _stop_tree(worker_id)
    return json.dumps({"subagent_id": worker_id, "state": get_worker(worker_id).state, "status": "stopped"})


def _close(worker_id: str, parent_agent: Any) -> str:
    worker = _ownable(worker_id, parent_agent)
    if worker is None:
        return tool_error(f"No worker '{worker_id}' in this conversation. Use action='list'.")
    _write("UPDATE delegation_workers SET state='closed', updated_at=? WHERE worker_id=?", (time.time(), worker_id))
    _stop_tree(worker_id)
    return json.dumps({"subagent_id": worker_id, "state": "closed"})


def _routes(parent_agent: Any) -> str:
    from agent.subagents.config import _load_config
    from agent.subagents.routes import live_routes
    routes, note = live_routes(_load_config(), parent_agent)
    return json.dumps({"action": "routes", "routes": routes, **({"note": note} if note else {})}, ensure_ascii=False)


def worker_action(action: str, subagent_id: Optional[str], message: Optional[str], parent_agent: Any, *,
                  background: bool = False, redirect: bool = False) -> str:
    """The conversation-level verbs of ``delegate_task``: every one takes a worker by id, whatever state it is in."""
    sid = (subagent_id or "").strip()
    if action == "routes":
        return _routes(parent_agent)
    if not sid:
        return tool_error(f"action='{action}' requires subagent_id (from the spawn response or action='list').")
    if action == "close":
        return _close(sid, parent_agent)
    if action == "stop":
        return _stop(sid, parent_agent)
    return _message(sid, message, parent_agent, background, redirect)
