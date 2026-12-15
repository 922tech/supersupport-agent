"""Session bootstrap (F0 prompt + MCP name→URL) — OpenSearch append-only."""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from opensearchpy import OpenSearch

from harness.config import MAX_VISIBLE_MESSAGES, Settings, get_settings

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
        bound_mcp_tools: dict[str, list[str]] | None = None,
        max_messages: int = MAX_VISIBLE_MESSAGES,
        memory_enabled: bool = True,
        ltm_enabled: bool = True,
        compress_prompt: str = "",
        compress: Any = None,
        middle_n: int = 0,
        context_window_budget: int = 0,
        mid_turn_checkpoint_every_n: int = 3,
        mid_turn_checkpoint_min_interval_s: float = 60.0,
        bridges=None,
        hooks_enabled: bool = True,
        max_llm_calls: int = 0,
        overwrite: bool = False,
    ) -> SessionConfig: ...

    @abstractmethod
    def delete(self, session_id: str) -> int:
        """Delete all config revisions for session_id. Returns deleted count."""
        ...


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
            try:
                self._client.indices.put_mapping(
                    index=self.index,
                    body={
                        "properties": {
                            "bound_mcp_tools": {"type": "object", "enabled": True},
                            "max_messages": {"type": "integer"},
                            "memory_enabled": {"type": "boolean"},
                            "ltm_enabled": {"type": "boolean"},
                            "compress_prompt": {"type": "text"},
                            "compress": {"type": "object", "enabled": True},
                            "middle_n": {"type": "integer"},
                            "context_window_budget": {"type": "integer"},
                            "mid_turn_checkpoint_every_n": {"type": "integer"},
                            "mid_turn_checkpoint_min_interval_s": {"type": "float"},
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "session config put_mapping skipped for %s: %s", self.index, exc
                )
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
                    "bound_mcp_tools": {"type": "object", "enabled": True},
                    "max_messages": {"type": "integer"},
                    "memory_enabled": {"type": "boolean"},
                    "ltm_enabled": {"type": "boolean"},
                    "compress_prompt": {"type": "text"},
                    "compress": {"type": "object", "enabled": True},
                    "middle_n": {"type": "integer"},
                    "context_window_budget": {"type": "integer"},
                    "mid_turn_checkpoint_every_n": {"type": "integer"},
                    "mid_turn_checkpoint_min_interval_s": {"type": "float"},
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
        bound_mcp_tools: dict[str, list[str]] | None = None,
        max_messages: int = MAX_VISIBLE_MESSAGES,
        memory_enabled: bool = True,
        ltm_enabled: bool = True,
        compress_prompt: str = "",
        compress: Any = None,
        middle_n: int = 0,
        context_window_budget: int = 0,
        mid_turn_checkpoint_every_n: int = 3,
        mid_turn_checkpoint_min_interval_s: float = 60.0,
        bridges=None,
        hooks_enabled: bool = True,
        max_llm_calls: int = 0,
        overwrite: bool = False,
    ) -> SessionConfig:
        from harness.compress_templates import (
            CompressTemplates,
            validate_compress_templates,
        )
        from harness.session import (
            SessionConfig,
            SessionExistsError,
            normalize_mcp_servers,
            normalize_session_id,
        )

        sid = normalize_session_id(session_id)
        prompt = (system_prompt or "").strip()
        if not prompt:
            raise ValueError("system_prompt is required")
        try:
            max_msg = int(max_messages)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_messages must be an integer") from exc
        if max_msg < 1:
            raise ValueError("max_messages must be >= 1")
        try:
            mid = int(middle_n or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("middle_n must be an integer") from exc
        if mid < 0:
            raise ValueError("middle_n must be >= 0")
        try:
            cwb = int(context_window_budget or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("context_window_budget must be an integer") from exc
        if cwb < 0:
            raise ValueError("context_window_budget must be >= 0")
        try:
            every_n = int(mid_turn_checkpoint_every_n)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "mid_turn_checkpoint_every_n must be an integer"
            ) from exc
        if every_n < 0:
            raise ValueError("mid_turn_checkpoint_every_n must be >= 0")
        try:
            min_interval = float(mid_turn_checkpoint_min_interval_s)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "mid_turn_checkpoint_min_interval_s must be a number"
            ) from exc
        if min_interval < 0:
            raise ValueError("mid_turn_checkpoint_min_interval_s must be >= 0")
        if isinstance(compress, CompressTemplates):
            templates = compress
        else:
            templates = CompressTemplates.from_dict(
                compress if isinstance(compress, dict) else {}
            )
        validate_compress_templates(templates)
        from harness.bridge import BridgesConfig

        _bridges = BridgesConfig.from_mapping(bridges)
        try:
            _max_llm_calls = int(max_llm_calls or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_llm_calls must be an integer") from exc
        if _max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0")
        _hooks_enabled = bool(hooks_enabled)
        from harness.turn_scope import (
            bound_mcp_tools_as_jsonable,
            normalize_bound_mcp_tools,
        )

        _bound = bound_mcp_tools_as_jsonable(
            normalize_bound_mcp_tools(bound_mcp_tools)
        )
        existing = self._latest_source(sid)
        if existing is not None and not overwrite:
            raise SessionExistsError(f"session already exists: {sid}")
        revision = int(existing.get("revision") or 0) + 1 if existing else 1
        cfg = SessionConfig(
            session_id=sid,
            system_prompt=prompt,
            mcp_servers=normalize_mcp_servers(mcp_servers),
            bound_mcp_tools=_bound,
            max_messages=max_msg,
            memory_enabled=bool(memory_enabled),
            ltm_enabled=bool(ltm_enabled),
            compress_prompt=(compress_prompt or "").strip(),
            compress=templates,
            middle_n=mid,
            context_window_budget=cwb,
            mid_turn_checkpoint_every_n=every_n,
            mid_turn_checkpoint_min_interval_s=min_interval,
            bridges=_bridges,
            hooks_enabled=_hooks_enabled,
            max_llm_calls=_max_llm_calls,
        )
        config_id = str(uuid.uuid4())
        doc = {
            **cfg.to_dict(),
            "config_id": config_id,
            "revision": revision,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.ensure_ready()
        # refresh=true so create → get in the same request sees the doc
        # (wait_for blocks until the next OS refresh cycle and can feel long)
        self._client.index(
            index=self.index,
            id=config_id,
            body=doc,
            params={"refresh": "true"},
        )
        logger.info(
            "session config append session=%s revision=%s id=%s",
            sid,
            revision,
            config_id,
        )
        return cfg

    def delete(self, session_id: str) -> int:
        """Delete all session config documents for one session."""
        from harness.session import normalize_session_id

        self.ensure_ready()
        sid = normalize_session_id(session_id)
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
