"""Session bootstrap (F0 prompt + MCP name→URL) — OpenSearch append-only."""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings

if TYPE_CHECKING:
    from harness.session import SessionConfig

logger = logging.getLogger(__name__)


class SessionConfigRepository(ABC):
    def ensure_ready(self) -> None:
        """Optional index warmup."""

    @abstractmethod
    def get(self, session_id: str) -> SessionConfig | None: ...

    @abstractmethod
    def create(
        self,
        *,
        session_id: str,
        system_prompt: str,
        mcp_servers: dict[str, str] | None = None,
        overwrite: bool = False,
    ) -> SessionConfig: ...


class OpenSearchSessionConfigRepository(SessionConfigRepository):
    """Append-only session bootstrap docs (prompt + MCP URLs, never secrets)."""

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
        return self._settings.opensearch_session_index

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
                    "config_id": {"type": "keyword"},
                    "session_id": {"type": "keyword"},
                    "system_prompt": {"type": "text"},
                    "mcp_servers": {"type": "object", "enabled": True},
                    "revision": {"type": "integer"},
                    "updated_at": {"type": "date"},
                }
            },
        }

    def _latest_source(self, session_id: str) -> dict[str, Any] | None:
        from harness.session import normalize_session_id

        self.ensure_ready()
        sid = normalize_session_id(session_id)
        res = self._client.search(
            index=self.index,
            body={
                "size": 1,
                "query": {"term": {"session_id": sid}},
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

    def get(self, session_id: str) -> SessionConfig | None:
        from harness.session import SessionConfig

        src = self._latest_source(session_id)
        if not src:
            return None
        try:
            return SessionConfig.from_dict(src)
        except Exception as exc:  # noqa: BLE001
            logger.warning("session config decode failed %s: %s", session_id, exc)
            return None

    def create(
        self,
        *,
        session_id: str,
        system_prompt: str,
        mcp_servers: dict[str, str] | None = None,
        overwrite: bool = False,
    ) -> SessionConfig:
        from harness.session import (
            SessionConfig,
            normalize_mcp_servers,
            normalize_session_id,
        )

        sid = normalize_session_id(session_id)
        prompt = (system_prompt or "").strip()
        if not prompt:
            raise ValueError("system_prompt is required")
        existing = self._latest_source(sid)
        if existing is not None and not overwrite:
            raise FileExistsError(f"session already exists: {sid}")
        revision = int(existing.get("revision") or 0) + 1 if existing else 1
        cfg = SessionConfig(
            session_id=sid,
            system_prompt=prompt,
            mcp_servers=normalize_mcp_servers(mcp_servers),
        )
        config_id = str(uuid.uuid4())
        doc = {
            **cfg.to_dict(),
            "config_id": config_id,
            "revision": revision,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.ensure_ready()
        # wait_for so create → get in the same request sees the doc
        self._client.index(
            index=self.index, id=config_id, body=doc, refresh="wait_for"
        )
        logger.info(
            "session config append session=%s revision=%s id=%s",
            sid,
            revision,
            config_id,
        )
        return cfg
