from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings
from harness.state import checkpoint_doc

logger = logging.getLogger(__name__)


class CheckpointRepository(ABC):
    @abstractmethod
    def ensure_ready(self) -> None: ...

    @abstractmethod
    def append(
        self, session_id: str, snapshot: dict[str, Any], *, refresh: bool = False
    ) -> str:
        """Append a new checkpoint document. Returns doc id.

        ``refresh=True`` makes the write immediately searchable (HITL pause/resume).
        """
        ...

    @abstractmethod
    def get_latest(self, session_id: str) -> dict[str, Any] | None:
        """Latest checkpoint for session (sort turn_index/updated_at desc)."""
        ...

    @abstractmethod
    def get_latest_for_confirmation(
        self, session_id: str, confirmation_id: str
    ) -> dict[str, Any] | None:
        """Latest checkpoint for session+confirmation_id (any status)."""
        ...

    @abstractmethod
    def delete_session(self, session_id: str) -> int:
        """Delete all checkpoints for session_id. Returns deleted count."""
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
            try:
                self._client.indices.put_mapping(
                    index=self.index,
                    body={
                        "properties": {
                            "compressed_through": {"type": "integer"},
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "checkpoint put_mapping compressed_through failed: %s", exc
                )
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
                    "compressed_through": {"type": "integer"},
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
                    "status": {"type": "keyword"},
                    "confirmation_id": {"type": "keyword"},
                    "approval_mode": {"type": "keyword"},
                    "pending": {"type": "object", "enabled": True},
                    "mcp_tools": {"type": "object", "enabled": True},
                    "messages_json": {"type": "text", "index": False},
                    "user_id": {"type": "keyword"},
                }
            },
        }

    def append(
        self, session_id: str, snapshot: dict[str, Any], *, refresh: bool = False
    ) -> str:
        self.ensure_ready()
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        # Field list owned by harness.state.checkpoint_doc (AgentState projection).
        doc = checkpoint_doc({**snapshot, "session_id": sid})
        checkpoint_id = str(doc["checkpoint_id"])
        self._client.index(
            index=self.index, id=checkpoint_id, body=doc, refresh=bool(refresh)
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

    def get_latest_for_confirmation(
        self, session_id: str, confirmation_id: str
    ) -> dict[str, Any] | None:
        self.ensure_ready()
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        if not sid or not cid:
            return None
        res = self._client.search(
            index=self.index,
            body={
                "size": 1,
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"session_id": sid}},
                            {"term": {"confirmation_id": cid}},
                        ]
                    }
                },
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

    def delete_session(self, session_id: str) -> int:
        """Delete all checkpoint documents for one session."""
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


class ResumeClaimRepository(ABC):
    """Create-only resume claims (doc id = confirmation_id).

    Also stores turn idempotency claims in the same index under ids
    ``turn:{session_id}:{idempotency_key}`` via ``try_create_doc`` / ``get_doc`` /
    ``put_doc``.
    """

    @abstractmethod
    def ensure_ready(self) -> None: ...

    @abstractmethod
    def try_claim(self, claim: Any) -> bool:
        """Insert claim. True if created; False if already claimed (conflict)."""
        ...

    @abstractmethod
    def get(self, confirmation_id: str) -> Any | None:
        """Return ResumeClaim or None."""
        ...

    def try_create_doc(self, doc_id: str, body: dict[str, Any]) -> bool:
        """Create-only generic claim doc. True if created; False on conflict."""
        raise NotImplementedError

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        """Return raw claim source or None."""
        raise NotImplementedError

    def put_doc(
        self, doc_id: str, body: dict[str, Any], *, refresh: bool = False
    ) -> None:
        """Upsert generic claim doc (used to complete / refresh expired claims)."""
        raise NotImplementedError


class OpenSearchResumeClaimRepository(ResumeClaimRepository):
    """Binary resume claims in OpenSearch (op_type=create)."""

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
        return self._settings.opensearch_resume_claim_index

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
                    "confirmation_id": {"type": "keyword"},
                    "session_id": {"type": "keyword"},
                    "created_at": {"type": "date"},
                    "kind": {"type": "keyword"},
                    "idempotency_key": {"type": "keyword"},
                    "request_hash": {"type": "keyword"},
                    "status": {"type": "keyword"},
                    "updated_at": {"type": "date"},
                    "response": {"type": "object", "enabled": False},
                }
            },
        }

    def try_claim(self, claim: Any) -> bool:
        from harness.hitl import ResumeClaim
        from opensearchpy.exceptions import ConflictError

        self.ensure_ready()
        if not isinstance(claim, ResumeClaim):
            claim = ResumeClaim.from_dict(claim)  # type: ignore[arg-type]
        if claim is None or not claim.confirmation_id:
            raise ValueError("confirmation_id required for resume claim")
        body = claim.to_dict()
        try:
            self._client.index(
                index=self.index,
                id=claim.confirmation_id,
                body=body,
                op_type="create",
                refresh=True,
            )
            return True
        except ConflictError:
            return False

    def get(self, confirmation_id: str) -> Any | None:
        from harness.hitl import ResumeClaim
        from opensearchpy.exceptions import NotFoundError

        self.ensure_ready()
        cid = (confirmation_id or "").strip()
        if not cid:
            return None
        try:
            res = self._client.get(index=self.index, id=cid)
        except NotFoundError:
            return None
        return ResumeClaim.from_dict(res.get("_source") or {})

    def try_create_doc(self, doc_id: str, body: dict[str, Any]) -> bool:
        from opensearchpy.exceptions import ConflictError

        self.ensure_ready()
        did = (doc_id or "").strip()
        if not did:
            raise ValueError("doc_id required")
        try:
            self._client.index(
                index=self.index,
                id=did,
                body=dict(body or {}),
                op_type="create",
                refresh=True,
            )
            return True
        except ConflictError:
            return False

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        from opensearchpy.exceptions import NotFoundError

        self.ensure_ready()
        did = (doc_id or "").strip()
        if not did:
            return None
        try:
            res = self._client.get(index=self.index, id=did)
        except NotFoundError:
            return None
        src = res.get("_source") or {}
        return dict(src) if isinstance(src, dict) else None

    def put_doc(
        self, doc_id: str, body: dict[str, Any], *, refresh: bool = False
    ) -> None:
        self.ensure_ready()
        did = (doc_id or "").strip()
        if not did:
            raise ValueError("doc_id required")
        self._client.index(
            index=self.index,
            id=did,
            body=dict(body or {}),
            refresh=bool(refresh),
        )
