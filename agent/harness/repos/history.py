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
    user_id: str = ""
    tool_name: str = ""
    tool_call_id: str = ""
    tool_calls_json: str = ""


class HistoryRepository(ABC):
    @abstractmethod
    def ensure_ready(self) -> None: ...

    @abstractmethod
    def append(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        refresh: bool = False,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_calls_json: str = "",
        turn_index: int | None = None,
        user_id: str = "",
    ) -> HistoryMessage: ...

    @abstractmethod
    def list_session(
        self,
        session_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
        visible_only: bool = False,
        latest: bool = False,
    ) -> tuple[list[HistoryMessage], int]: ...

    @abstractmethod
    def next_turn_index(self, session_id: str) -> int: ...

    @abstractmethod
    def get_by_id(
        self, session_id: str, turn_id: str
    ) -> HistoryMessage | None: ...

    @abstractmethod
    def search_session(
        self,
        session_id: str,
        query: str,
        *,
        top_k: int = 5,
        visible_only: bool = False,
    ) -> list[tuple[HistoryMessage, float]]:
        """Full-text search within one session. Returns (message, score) hits."""
        ...

    @abstractmethod
    def delete_session(self, session_id: str) -> int:
        """Delete all history docs for session_id. Returns deleted count."""
        ...


class OpenSearchHistoryRepository(HistoryRepository):
    """Conversation history in OpenSearch; creates index on first use."""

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
        return self._settings.opensearch_history_index

    def ensure_ready(self) -> None:
        if self._ready:
            return
        if not self._client.indices.exists(index=self.index):
            self._client.indices.create(index=self.index, body=self._index_body())
            logger.info("Created OpenSearch index %s", self.index)
        else:
            # Existing deploys: add user_id if missing (idempotent put_mapping).
            try:
                self._client.indices.put_mapping(
                    index=self.index,
                    body={"properties": {"user_id": {"type": "keyword"}}},
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("history put_mapping user_id failed: %s", exc)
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
                    "user_id": {"type": "keyword"},
                    "turn_id": {"type": "keyword"},
                    "turn_index": {"type": "integer"},
                    "role": {"type": "keyword"},
                    "content": {"type": "text"},
                    "tool_name": {"type": "keyword"},
                    "tool_call_id": {"type": "keyword"},
                    "tool_calls_json": {"type": "text"},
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

    def append(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        refresh: bool = False,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_calls_json: str = "",
        turn_index: int | None = None,
        user_id: str = "",
    ) -> HistoryMessage:
        self.ensure_ready()
        idx = (
            int(turn_index)
            if turn_index is not None
            else self.next_turn_index(session_id)
        )
        turn_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        uid = (user_id or "").strip()
        doc = {
            "session_id": session_id,
            "user_id": uid,
            "turn_id": turn_id,
            "turn_index": idx,
            "role": role,
            "content": content,
            "tool_name": tool_name or "",
            "tool_call_id": tool_call_id or "",
            "tool_calls_json": tool_calls_json or "",
            "created_at": created_at,
        }
        self._client.index(index=self.index, id=turn_id, body=doc, refresh=refresh)
        return HistoryMessage(
            session_id=session_id,
            turn_index=idx,
            role=role,
            content=content,
            turn_id=turn_id,
            created_at=created_at,
            user_id=uid,
            tool_name=tool_name or "",
            tool_call_id=tool_call_id or "",
            tool_calls_json=tool_calls_json or "",
        )

    def _from_source(self, s: dict[str, Any], *, session_id: str = "") -> HistoryMessage:
        return HistoryMessage(
            session_id=s.get("session_id", session_id),
            turn_index=int(s.get("turn_index", 0)),
            role=s.get("role", ""),
            content=s.get("content", ""),
            turn_id=s.get("turn_id", ""),
            created_at=s.get("created_at", ""),
            user_id=s.get("user_id", "") or "",
            tool_name=s.get("tool_name", "") or "",
            tool_call_id=s.get("tool_call_id", "") or "",
            tool_calls_json=s.get("tool_calls_json", "") or "",
        )

    @staticmethod
    def _is_visible(msg: HistoryMessage) -> bool:
        """User-facing turns only: user/assistant text, no tools or tool-call rows."""
        if msg.role not in ("user", "assistant"):
            return False
        if msg.tool_calls_json:
            return False
        return True

    def list_session(
        self,
        session_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
        visible_only: bool = False,
        latest: bool = False,
    ) -> tuple[list[HistoryMessage], int]:
        self.ensure_ready()
        size = max(1, min(int(limit), 500))
        frm = max(0, int(offset))
        order = "desc" if latest else "asc"
        if visible_only:
            # Cap is ~100 visible turns; fetch role-filtered window then paginate.
            res = self._client.search(
                index=self.index,
                body={
                    "from": 0,
                    "size": 500,
                    "track_total_hits": True,
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"session_id": session_id}},
                                {"terms": {"role": ["user", "assistant"]}},
                            ]
                        }
                    },
                    "sort": [{"turn_index": {"order": order}}],
                },
            )
            all_msgs = [
                self._from_source(hit["_source"], session_id=session_id)
                for hit in res.get("hits", {}).get("hits", [])
            ]
            visible = [m for m in all_msgs if self._is_visible(m)]
            if latest:
                # Newest-first window (offset skips already-loaded newest), then chronological.
                page = visible[frm : frm + size]
                page.reverse()
                return page, len(visible)
            return visible[frm : frm + size], len(visible)

        if latest:
            res = self._client.search(
                index=self.index,
                body={
                    "from": frm,
                    "size": size,
                    "track_total_hits": True,
                    "query": {"term": {"session_id": session_id}},
                    "sort": [{"turn_index": {"order": "desc"}}],
                },
            )
            hits = res.get("hits", {})
            total_raw = hits.get("total", 0)
            if isinstance(total_raw, dict):
                total = int(total_raw.get("value") or 0)
            else:
                total = int(total_raw or 0)
            msgs = [
                self._from_source(hit["_source"], session_id=session_id)
                for hit in hits.get("hits", [])
            ]
            msgs.reverse()
            return msgs, total

        res = self._client.search(
            index=self.index,
            body={
                "from": frm,
                "size": size,
                "track_total_hits": True,
                "query": {"term": {"session_id": session_id}},
                "sort": [{"turn_index": {"order": "asc"}}],
            },
        )
        hits = res.get("hits", {})
        total_raw = hits.get("total", 0)
        if isinstance(total_raw, dict):
            total = int(total_raw.get("value") or 0)
        else:
            total = int(total_raw or 0)
        msgs = [
            self._from_source(hit["_source"], session_id=session_id)
            for hit in hits.get("hits", [])
        ]
        return msgs, total

    def get_by_id(self, session_id: str, turn_id: str) -> HistoryMessage | None:
        self.ensure_ready()
        sid = (session_id or "").strip()
        tid = (turn_id or "").strip()
        if not sid or not tid:
            return None
        try:
            res = self._client.get(index=self.index, id=tid)
        except Exception:  # noqa: BLE001
            return None
        src = (res or {}).get("_source") or {}
        if src.get("session_id") != sid:
            return None
        return self._from_source(src, session_id=sid)

    def search_session(
        self,
        session_id: str,
        query: str,
        *,
        top_k: int = 5,
        visible_only: bool = False,
    ) -> list[tuple[HistoryMessage, float]]:
        self.ensure_ready()
        sid = (session_id or "").strip()
        q = (query or "").strip()
        if not sid or not q:
            return []
        # Exact ref lookup: "ref=<turn_id>" or bare uuid-looking id
        ref = q
        if q.lower().startswith("ref="):
            ref = q.split("=", 1)[1].strip()
        by_id = self.get_by_id(sid, ref)
        if by_id is not None:
            if visible_only and not self._is_visible(by_id):
                return []
            return [(by_id, 1.0)]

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
                    self._from_source(s, session_id=sid),
                    float(hit.get("_score") or 0.0),
                )
            )
        if visible_only:
            out = [(m, sc) for m, sc in out if self._is_visible(m)]
        return out

    def delete_session(self, session_id: str) -> int:
        """Delete all history documents for one session."""
        self.ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            return 0
        res = self._client.delete_by_query(
            index=self.index,
            body={"query": {"term": {"session_id": sid}}},
            params={"refresh": "true", "conflicts": "proceed"},
        )
        try:
            return int((res or {}).get("deleted") or 0)
        except (TypeError, ValueError):
            return 0
