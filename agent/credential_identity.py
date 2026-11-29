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
    """Identity of the credential the agent's primary client dispatches with (main loop calls).

    Uses the entry id Hermes already tracks for failure attribution (``_credential_pool_entry_id``), falling back to
    matching the agent's key against its bound pool. Never raises."""
    try:
        pool = getattr(agent, "_credential_pool", None)
        if pool is None:
            return None
        entry_id = getattr(agent, "_credential_pool_entry_id", None)
        if not (isinstance(entry_id, str) and entry_id):
            entry_id = pool.entry_id_for_api_key(getattr(agent, "api_key", None) or None)
        if not entry_id:
            return None
        for entry in pool.entries():
            if getattr(entry, "id", None) == entry_id:
                return entry_identity(entry)
    except Exception:
        logger.debug("credential identity for agent unavailable", exc_info=True)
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
