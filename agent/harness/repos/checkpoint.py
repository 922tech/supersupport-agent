from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)


class CheckpointRepository(ABC):
    @abstractmethod
    def ensure_ready(self) -> None: ...

    @abstractmethod
    def append(self, session_id: str, snapshot: dict[str, Any]) -> str:
        """Append a new checkpoint document. Returns doc id."""
        ...

    @abstractmethod
    def get_latest(self, session_id: str) -> dict[str, Any] | None:
        """Latest checkpoint for session (sort turn_index/updated_at desc)."""
        ...


class OpenSearchCheckpointRepository(CheckpointRepository):
    """Append-only session checkpoints in OpenSearch (multiversion; read latest)."""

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
        return self._settings.opensearch_checkpoint_index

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
            "settings": {
                "index": {
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "session_id": {"type": "keyword"},
                    "checkpoint_id": {"type": "keyword"},
                    "turn_index": {"type": "integer"},
                    "updated_at": {"type": "date"},
                    "was_compressed": {"type": "boolean"},
                    "reply": {"type": "text"},
                    "system": {"type": "text"},
                    "user_md": {"type": "text"},
                    "agent_md": {"type": "text"},
                    "ltm": {"type": "text"},
                    "start_turns": {"type": "text"},
                    "compressed": {"type": "text"},
                    "middle_turns": {"type": "text"},
                    "tail_turns": {"type": "text"},
                    "datetime_line": {"type": "keyword"},
                    "user_text": {"type": "text"},
                }
            },
        }

    def append(self, session_id: str, snapshot: dict[str, Any]) -> str:
        self.ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        checkpoint_id = str(uuid.uuid4())
        updated_at = datetime.now(timezone.utc).isoformat()
        doc = {
            "session_id": sid,
            "checkpoint_id": checkpoint_id,
            "turn_index": int(snapshot.get("turn_index") or 0),
            "updated_at": updated_at,
            "was_compressed": bool(snapshot.get("was_compressed")),
            "reply": snapshot.get("reply") or "",
            "system": snapshot.get("system") or "",
            "user_md": snapshot.get("user_md") or "",
            "agent_md": snapshot.get("agent_md") or "",
            "ltm": snapshot.get("ltm") or "",
            "start_turns": snapshot.get("start_turns") or "",
            "compressed": snapshot.get("compressed") or "",
            "middle_turns": snapshot.get("middle_turns") or "",
            "tail_turns": snapshot.get("tail_turns") or "",
            "datetime_line": snapshot.get("datetime_line") or "",
            "user_text": snapshot.get("user_text") or "",
        }
        self._client.index(
            index=self.index, id=checkpoint_id, body=doc, refresh=False
        )
        return checkpoint_id

    def get_latest(self, session_id: str) -> dict[str, Any] | None:
        self.ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return None
        res = self._client.search(
            index=self.index,
            body={
                "size": 1,
                "query": {"term": {"session_id": sid}},
                "sort": [
                    {"turn_index": {"order": "desc"}},
                    {"updated_at": {"order": "desc"}},
                ],
            },
        )
        hits = res.get("hits", {}).get("hits", [])
        if not hits:
            return None
        return dict(hits[0].get("_source") or {})
