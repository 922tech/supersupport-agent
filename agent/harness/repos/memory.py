"""Session memory (USER / AGENT notes) — OpenSearch append-only by default."""

from __future__ import annotations

import logging
import uuid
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


def _partition(
    target: str, *, session_id: str, user_id: str, default_user: str
) -> tuple[str, str]:
    """Return (partition_field, partition_value) for latest queries."""
    if target == "user":
        uid = (user_id or default_user or "").strip()
        if not uid:
            raise ValueError("user_id required for user memory")
        return "user_id", uid
    sid = (session_id or "").strip()
    if not sid:
        raise ValueError("session_id required for agent memory")
    return "session_id", sid


class OpenSearchSessionMemoryRepository(SessionMemoryRepository):
    """Append-only USER/AGENT markdown snapshots in OpenSearch.

    Each ``write`` inserts a new document (never update-in-place). ``read`` returns
    the latest revision for the partition key (user_id for USER, session_id for AGENT).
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
                    "revision": {"type": "integer"},
                    "content": {"type": "text"},
                    "updated_at": {"type": "date"},
                }
            },
        }

    def _get_latest_source(
        self, target: str, *, session_id: str, user_id: str
    ) -> dict[str, Any] | None:
        self.ensure_ready()
        field, value = _partition(
            target,
            session_id=session_id,
            user_id=user_id,
            default_user=self._settings.ltm_user_id,
        )
        res = self._client.search(
            index=self.index,
            body={
                "size": 1,
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"target": target}},
                            {"term": {field: value}},
                        ]
                    }
                },
                "sort": [
                    {"revision": {"order": "desc"}},
                    {"updated_at": {"order": "desc"}},
                ],
            },
        )
        hits = res.get("hits", {}).get("hits", [])
        if not hits:
            return None
        return dict(hits[0].get("_source") or {})

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        t = _normalize_target(target)
        src = self._get_latest_source(t, session_id=session_id, user_id=user_id)
        if not src:
            return ""
        return str(src.get("content") or "")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        t = _normalize_target(target)
        field, value = _partition(
            t,
            session_id=session_id,
            user_id=user_id,
            default_user=self._settings.ltm_user_id,
        )
        latest = self._get_latest_source(t, session_id=session_id, user_id=user_id)
        revision = int(latest.get("revision") or 0) + 1 if latest else 1
        memory_id = str(uuid.uuid4())
        uid = (user_id or self._settings.ltm_user_id or "").strip()
        sid = (session_id or "").strip()
        doc = {
            "memory_id": memory_id,
            "target": t,
            "user_id": uid if t == "user" else (uid or ""),
            "session_id": sid if t == "agent" else (sid or ""),
            "revision": revision,
            "content": content or "",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        # Normalize partition fields explicitly
        doc[field] = value
        self.ensure_ready()
        self._client.index(index=self.index, id=memory_id, body=doc, refresh=False)
        logger.info(
            "memory append target=%s %s=%s revision=%s id=%s",
            t,
            field,
            value,
            revision,
            memory_id,
        )


class FileSessionMemoryRepository(SessionMemoryRepository):
    """Legacy file backend (USER.md / AGENT.md). Prefer OpenSearch in production."""

    _FILES = {"user": "USER.md", "agent": "AGENT.md"}

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._settings.session_data_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str, target: str, *, user_id: str = "") -> Path:
        t = _normalize_target(target)
        name = self._FILES[t]
        root = self._settings.session_data_dir
        if t == "user":
            uid = (user_id or self._settings.ltm_user_id or "").strip()
            if not uid:
                raise ValueError("user_id required for USER.md")
            d = root / "users" / uid
        else:
            sid = (session_id or "").strip()
            if not sid:
                raise ValueError("session_id required for AGENT.md")
            d = root / "sessions" / sid
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        path = self._path(session_id, target, user_id=user_id)
        if not path.exists():
            if _normalize_target(target) == "user" and session_id:
                legacy = self._settings.session_data_dir / session_id / "USER.md"
                if legacy.exists():
                    text = legacy.read_text(encoding="utf-8")
                    path.write_text(text, encoding="utf-8")
                    return text
            return ""
        return path.read_text(encoding="utf-8")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        path = self._path(session_id, target, user_id=user_id)
        path.write_text(content, encoding="utf-8")
