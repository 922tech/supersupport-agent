from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoryMessage:
    session_id: str
    turn_index: int
    role: str
    content: str
    turn_id: str
    created_at: str


class HistoryRepository(ABC):
    @abstractmethod
    def ensure_ready(self) -> None: ...

    @abstractmethod
    def append(self, session_id: str, role: str, content: str) -> HistoryMessage: ...

    @abstractmethod
    def list_session(self, session_id: str) -> list[HistoryMessage]: ...

    @abstractmethod
    def next_turn_index(self, session_id: str) -> int: ...

    @abstractmethod
    def search_session(
        self, session_id: str, query: str, *, top_k: int = 5
    ) -> list[tuple[HistoryMessage, float]]:
        """Full-text search within one session. Returns (message, score) hits."""
        ...


class OpenSearchHistoryRepository(HistoryRepository):
    """Conversation history in OpenSearch; creates index on first use."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenSearch | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client or OpenSearch(
            hosts=[
                {
                    "host": self._settings.opensearch_host,
                    "port": self._settings.opensearch_port,
                }
            ],
            http_auth=(
                self._settings.opensearch_user,
                self._settings.opensearch_password,
            ),
            use_ssl=False,
            verify_certs=False,
        )
        self._ready = False

    @property
    def index(self) -> str:
        return self._settings.opensearch_history_index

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
        dims = self._settings.embedding_dims
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "session_id": {"type": "keyword"},
                    "turn_id": {"type": "keyword"},
                    "turn_index": {"type": "integer"},
                    "role": {"type": "keyword"},
                    "content": {"type": "text"},
                    "content_embedding": {
                        "type": "knn_vector",
                        "dimension": dims,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "nmslib",
                            "parameters": {"ef_construction": 128, "m": 16},
                        },
                    },
                    "created_at": {"type": "date"},
                }
            },
        }

    def next_turn_index(self, session_id: str) -> int:
        self.ensure_ready()
        res = self._client.search(
            index=self.index,
            body={
                "size": 1,
                "query": {"term": {"session_id": session_id}},
                "sort": [{"turn_index": {"order": "desc"}}],
            },
        )
        hits = res.get("hits", {}).get("hits", [])
        if not hits:
            return 0
        return int(hits[0]["_source"]["turn_index"]) + 1

    def append(self, session_id: str, role: str, content: str) -> HistoryMessage:
        self.ensure_ready()
        turn_index = self.next_turn_index(session_id)
        turn_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        # Skip embedding for now (field reserved at 1536-d). Add vectors later.
        doc = {
            "session_id": session_id,
            "turn_id": turn_id,
            "turn_index": turn_index,
            "role": role,
            "content": content,
            "created_at": created_at,
        }
        self._client.index(index=self.index, id=turn_id, body=doc, refresh=True)
        return HistoryMessage(
            session_id=session_id,
            turn_index=turn_index,
            role=role,
            content=content,
            turn_id=turn_id,
            created_at=created_at,
        )

    def list_session(self, session_id: str) -> list[HistoryMessage]:
        self.ensure_ready()
        res = self._client.search(
            index=self.index,
            body={
                "size": 500,
                "query": {"term": {"session_id": session_id}},
                "sort": [{"turn_index": {"order": "asc"}}],
            },
        )
        out: list[HistoryMessage] = []
        for hit in res.get("hits", {}).get("hits", []):
            s = hit["_source"]
            out.append(
                HistoryMessage(
                    session_id=s["session_id"],
                    turn_index=int(s["turn_index"]),
                    role=s["role"],
                    content=s["content"],
                    turn_id=s["turn_id"],
                    created_at=s["created_at"],
                )
            )
        return out

    def search_session(
        self, session_id: str, query: str, *, top_k: int = 5
    ) -> list[tuple[HistoryMessage, float]]:
        self.ensure_ready()
        sid = (session_id or "").strip()
        q = (query or "").strip()
        if not sid or not q:
            return []
        k = max(1, min(int(top_k), 20))
        body: dict[str, Any] = {
            "size": k,
            "query": {
                "bool": {
                    "filter": [{"term": {"session_id": sid}}],
                    "must": [
                        {
                            "match": {
                                "content": {
                                    "query": q,
                                    "operator": "or",
                                }
                            }
                        }
                    ],
                }
            },
        }
        res = self._client.search(index=self.index, body=body)
        out: list[tuple[HistoryMessage, float]] = []
        for hit in res.get("hits", {}).get("hits", []):
            s = hit.get("_source") or {}
            out.append(
                (
                    HistoryMessage(
                        session_id=s.get("session_id", sid),
                        turn_index=int(s.get("turn_index", 0)),
                        role=s.get("role", ""),
                        content=s.get("content", ""),
                        turn_id=s.get("turn_id", ""),
                        created_at=s.get("created_at", ""),
                    ),
                    float(hit.get("_score") or 0.0),
                )
            )
        return out
