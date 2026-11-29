"""Which pooled credential a provider call went out on, as a non-secret identity for plugin hooks.

Spend and quota observers (``post_api_request``, ``post_auxiliary_call``, ``pre_llm_call``) need to tell two
credentials of one provider apart: an API key that bills dollars and an OAuth login that draws a subscription are
both ``provider="anthropic"``, with the same base URL and the same price table. The identity is the credential pool's
own bookkeeping (``id``, ``label``, ``auth_type``, ``source``, ``priority``), never a token or a hash of one.

``None`` means Hermes cannot attribute the call to a pool entry (no pool for the provider, or an explicit key no entry
holds); an observer must treat that as unknown, never as a particular credential.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

IDENTITY_FIELDS = ("id", "label", "auth_type", "source", "priority")
# Pool lookups for auxiliary clients read the persisted pool; cache the answer per (provider, token digest) so a
# burst of auxiliary calls costs one read. The digest is process-local and never leaves this module.
_CACHE_TTL_S = 300.0
_cache: dict[tuple[str, str], tuple[float, Optional[dict[str, Any]]]] = {}
_cache_lock = threading.Lock()


def entry_identity(entry: Any) -> Optional[dict[str, Any]]:
    """The non-secret identity of one pool entry (``PooledCredential``-shaped), or None."""
    if entry is None:
        return None
    entry_id = getattr(entry, "id", None)
    if not isinstance(entry_id, str) or not entry_id:
        return None
    out: dict[str, Any] = {}
    for name in IDENTITY_FIELDS:
        value = getattr(entry, name, None)
        out[name] = value if isinstance(value, (str, int)) and not isinstance(value, bool) else None
    return out


def agent_credential(agent: Any) -> Optional[dict[str, Any]]:
    """Identity of the credential the agent's next main-loop request actually carries.

    The lease is the entry id Hermes tracks for failure attribution (``_credential_pool_entry_id``); the dispatched
    key is what the client sends (``dispatched_token``). They normally agree and the lease's identity is returned.
    When the dispatched key is a different credential (another pool entry, or a key no entry holds), the returned
    identity is the dispatched one, with ``"leased"`` naming the lease and ``"mismatch": True``, and a WARNING is
    logged once per change (``check_dispatched_credential``). Never raises."""
    try:
        return _resolve_agent_credential(agent)[0]
    except Exception:
        logger.debug("credential identity for agent unavailable", exc_info=True)
    return None


def dispatched_token(agent: Any) -> Optional[str]:
    """The key the agent's primary client sends: the native Anthropic-messages client keeps its own copy, which a
    refresh can change independently of ``api_key``."""
    if getattr(agent, "api_mode", None) == "anthropic_messages":
        native = getattr(agent, "_anthropic_api_key", None)
        if isinstance(native, str) and native.strip():
            return native.strip()
    key = getattr(agent, "api_key", None)
    return key.strip() if isinstance(key, str) and key.strip() else None


def _digest(token: Optional[str]) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest() if token else ""


def _resolve_agent_credential(agent: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """``(identity, drift)``: drift is a human-readable description when the dispatched credential is not the
    leased one in a way that changes who pays (another entry, or a static key replaced), else None. Memoized on the
    agent per (lease, dispatched key) so the per-request check is a hash and a compare."""
    pool = getattr(agent, "_credential_pool", None)
    if pool is None:
        return None, None
    lease_id = getattr(agent, "_credential_pool_entry_id", None)
    token = dispatched_token(agent)
    if not (isinstance(lease_id, str) and lease_id):
        lease_id = pool.entry_id_for_api_key(token)
    memo_key = (lease_id or "", _digest(token))
    memo = getattr(agent, "_credential_identity_memo", None)
    if isinstance(memo, tuple) and len(memo) == 3 and memo[0] == memo_key:
        return memo[1], memo[2]
    entries = list(pool.entries())
    leased = next((e for e in entries if getattr(e, "id", None) == lease_id), None) if lease_id else None
    identity, drift = (entry_identity(leased) if leased is not None else None), None
    if leased is not None and token and getattr(leased, "runtime_api_key", None) != token:
        holders = [e for e in entries if getattr(e, "runtime_api_key", None) == token]
        leased_identity = entry_identity(leased)
        if len(holders) == 1:
            identity = {**(entry_identity(holders[0]) or {}), "leased": leased_identity, "mismatch": True}
            drift = (f"requests carry pool entry {holders[0].id} ({getattr(holders[0], 'auth_type', None)}) "
                     f"instead of the leased entry {leased.id} ({getattr(leased, 'auth_type', None)})")
        elif getattr(leased, "auth_type", None) != "oauth":
            # A static key never rotates: anything else on the wire replaced it.
            from agent.credential_pool import _normalize_pool_auth_type

            inferred = _normalize_pool_auth_type(str(getattr(leased, "provider", "") or ""), token, None)
            identity = {"id": None, "label": None, "auth_type": inferred if inferred == "oauth" else None,
                        "source": "unpooled", "priority": None, "leased": leased_identity, "mismatch": True}
            drift = (f"requests carry a credential outside the pool ({identity['auth_type'] or 'unknown type'}) "
                     f"instead of the leased {getattr(leased, 'auth_type', None)} entry {leased.id}")
        # A leased OAuth login whose token was refreshed outside the pool is the same grant: keep its identity.
    agent._credential_identity_memo = (memo_key, identity, drift)
    return identity, drift


def check_dispatched_credential(agent: Any) -> Optional[dict[str, Any]]:
    """Per-request guard: the dispatched credential's identity, logging a WARNING the first time requests stop
    carrying the leased credential (so a silent swap of who pays cannot go unnoticed). Never raises."""
    try:
        identity, drift = _resolve_agent_credential(agent)
        memo = getattr(agent, "_credential_identity_memo", None)
        key = memo[0] if isinstance(memo, tuple) and memo else None
        if drift and getattr(agent, "_credential_drift_warned", None) != key:
            agent._credential_drift_warned = key
            logger.warning("Credential mismatch on provider %s (session %s): %s",
                           getattr(agent, "provider", None) or "?", getattr(agent, "session_id", None) or "none",
                           drift)
        return identity
    except Exception:
        logger.debug("dispatched credential check failed", exc_info=True)
        return None


def _client_token(client: Any) -> Optional[str]:
    for attr in ("api_key", "auth_token"):
        value = getattr(client, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _lookup(provider: str, token: str) -> Optional[dict[str, Any]]:
    from agent.credential_pool import PooledCredential
    from hermes_cli.auth import read_credential_pool

    raw = read_credential_pool(provider)
    entries = raw if isinstance(raw, list) else []
    matches = []
    for payload in entries:
        if not isinstance(payload, dict):
            continue
        try:
            entry = PooledCredential.from_dict(provider, payload)
            key = entry.runtime_api_key
        except Exception:
            continue
        if key and key.strip() == token:
            matches.append(entry)
    return entry_identity(matches[0]) if len(matches) == 1 else None


def client_credential(provider: str, client: Any) -> Optional[dict[str, Any]]:
    """Identity of the pool entry whose key ``client`` holds (auxiliary calls build their own clients). Read-only:
    the persisted pool is read, never selected, rotated or refreshed. Never raises."""
    slug = str(provider or "").strip().lower()
    token = _client_token(client)
    if not slug or not token:
        return None
    key = (slug, hashlib.sha256(token.encode("utf-8")).hexdigest())
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None and now - hit[0] < _CACHE_TTL_S:
            return dict(hit[1]) if hit[1] else None
    try:
        identity = _lookup(slug, token)
    except Exception:
        logger.debug("credential identity lookup failed for %s", slug, exc_info=True)
        identity = None
    with _cache_lock:
        _cache[key] = (now, identity)
    return dict(identity) if identity else None


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
