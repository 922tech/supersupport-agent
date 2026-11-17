"""Read latest session checkpoint from OpenSearch (compression proof)."""

from __future__ import annotations

import os
import time
from typing import Any, Callable

from opensearchpy import OpenSearch


def _client() -> OpenSearch:
    host = os.environ.get("OPENSEARCH_HOST", "127.0.0.1")
    port = int(os.environ.get("OPENSEARCH_PORT", "1201"))
    user = os.environ.get("OPENSEARCH_USER", "admin")
    password = os.environ.get("OPENSEARCH_PASSWORD", "")
    kw: dict[str, Any] = {
        "hosts": [{"host": host, "port": port}],
        "use_ssl": os.environ.get("OPENSEARCH_SSL", "").lower()
        in ("1", "true", "yes"),
        "verify_certs": False,
        "ssl_show_warn": False,
    }
    if user:
        kw["http_auth"] = (user, password)
    return OpenSearch(**kw)


def checkpoint_index() -> str:
    return os.environ.get(
        "OPENSEARCH_CHECKPOINT_INDEX", "supersupport_checkpoints"
    )


def get_latest_checkpoint(session_id: str) -> dict[str, Any] | None:
    """Return latest checkpoint doc or None."""
    sid = (session_id or "").strip()
    if not sid:
        return None
    client = _client()
    index = checkpoint_index()
    if not client.indices.exists(index=index):
        return None
    body = {
        "size": 1,
        "sort": [
            {"turn_index": {"order": "desc"}},
            {"updated_at": {"order": "desc"}},
        ],
        "query": {"term": {"session_id": sid}},
    }
    res = client.search(index=index, body=body)
    hits = (res.get("hits") or {}).get("hits") or []
    if not hits:
        return None
    return dict(hits[0].get("_source") or {})


def wait_for_checkpoint(
    session_id: str,
    *,
    predicate: Callable[[dict[str, Any]], bool],
    timeout_s: float = 30.0,
    interval_s: float = 0.4,
) -> dict[str, Any]:
    """Poll until predicate(doc) is true or timeout."""
    deadline = time.time() + timeout_s
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        last = get_latest_checkpoint(session_id)
        if last is not None and predicate(last):
            return last
        time.sleep(interval_s)
    raise AssertionError(
        f"checkpoint predicate not met for session={session_id!r}; last={last!r}"
    )
