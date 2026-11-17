"""USER / AGENT standing notes — OpenSearch, both keyed by user across sessions."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)

_VALID_TARGETS = frozenset({"user", "agent"})


class SessionMemoryRepository(ABC):
    def ensure_ready(self) -> None:
        """Optional index / schema warmup."""

    @abstractmethod
    def read(self, session_id: str, target: str, *, user_id: str = "") -> str: ...

    @abstractmethod
    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None: ...


def _normalize_target(target: str) -> str:
    t = (target or "").strip().lower()
    if t not in _VALID_TARGETS:
        raise ValueError(f"Unknown memory target: {target}")
    return t


def _require_user_id(user_id: str) -> str:
    uid = (user_id or "").strip()
    if not uid:
        raise ValueError("user_id required for memory")
    return uid


class OpenSearchSessionMemoryRepository(SessionMemoryRepository):
    """USER/AGENT markdown in OpenSearch — one document per user + target.

    Doc ids: ``user-<user_id>`` / ``agent-<user_id>``. Both are cross-session.
    Writes use ``update`` with ``doc_as_upsert`` and ``retry_on_conflict``.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenSearch | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            from harness.clients import get_opensearch_client

            self._client = get_opensearch_client()
        self._ready = False

    @property
    def index(self) -> str:
        return self._settings.opensearch_memory_index

    def ensure_ready(self) -> None:
        if self._ready:
            return
        if not self._client.indices.exists(index=self.index):
            self._client.indices.create(index=self.index, body=self._index_body())
            logger.info("Created OpenSearch index %s", self.index)
        else:
            logger.info("OpenSearch index %s already exists", self.index)
        self._ready = True

    def _index_body(self) -> dict[str, Any]:
        return {
            "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
            "mappings": {
                "properties": {
                    "memory_id": {"type": "keyword"},
                    "target": {"type": "keyword"},
                    "user_id": {"type": "keyword"},
                    "session_id": {"type": "keyword"},
                    "content": {"type": "text"},
                    "updated_at": {"type": "date"},
                }
            },
        }

    @staticmethod
    def _doc_id(target: str, user_id: str) -> str:
        t = _normalize_target(target)
        uid = _require_user_id(user_id)
        return f"{t}-{uid}"

    def _get_source(
        self, target: str, *, user_id: str
    ) -> dict[str, Any] | None:
        self.ensure_ready()
        doc_id = self._doc_id(target, user_id)
        try:
            res = self._client.get(index=self.index, id=doc_id)
        except Exception:  # noqa: BLE001
            return None
        if not res or not res.get("found", True):
            # opensearch-py raises on 404 usually; keep guard
            src = (res or {}).get("_source")
            return dict(src) if src else None
        src = res.get("_source")
        return dict(src) if src else None

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        if not (user_id or "").strip():
            return ""
        t = _normalize_target(target)
        src = self._get_source(t, user_id=user_id)
        if not src:
            return ""
        return str(src.get("content") or "")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        t = _normalize_target(target)
        uid = _require_user_id(user_id)
        doc_id = self._doc_id(t, uid)
        doc = {
            "memory_id": doc_id,
            "target": t,
            "user_id": uid,
            "session_id": (session_id or "").strip(),  # last-touch audit only
            "content": content or "",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.ensure_ready()
        self._client.update(
            index=self.index,
            id=doc_id,
            body={"doc": doc, "doc_as_upsert": True},
            params={"retry_on_conflict": 3, "refresh": "true"},
        )
        logger.info(
            "memory upsert target=%s user_id=%s id=%s",
            t,
            uid,
            doc_id,
        )


class FileSessionMemoryRepository(SessionMemoryRepository):
    """Legacy file backend (USER.md / AGENT.md). Prefer OpenSearch in production."""

    _FILES = {"user": "USER.md", "agent": "AGENT.md"}

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._settings.session_data_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str, target: str, *, user_id: str = "") -> Path:
        _ = session_id
        t = _normalize_target(target)
        name = self._FILES[t]
        uid = _require_user_id(user_id)
        d = self._settings.session_data_dir / "users" / uid
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        if not (user_id or "").strip():
            return ""
        path = self._path(session_id, target, user_id=user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        path = self._path(session_id, target, user_id=user_id)
        path.write_text(content, encoding="utf-8")
