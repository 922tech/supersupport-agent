from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import psycopg
from mem0 import Memory

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)

_METADATA_DDL = """
CREATE TABLE IF NOT EXISTS memory_metadata (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL DEFAULT '',
  session_id TEXT NOT NULL DEFAULT '',
  memory TEXT NOT NULL DEFAULT '',
  event TEXT NOT NULL DEFAULT 'add',
  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_memory_metadata_user ON memory_metadata (user_id);
CREATE INDEX IF NOT EXISTS idx_memory_metadata_session ON memory_metadata (session_id);
"""


class LongTermMemoryRepository(ABC):
    def ensure_ready(self) -> None:
        """Optional warmup (indexes, schema)."""

    @abstractmethod
    def fetch(self, session_id: str, query: str) -> str:
        """Return LTM snippets for this turn, or empty string if unavailable."""

    @abstractmethod
    def remember(self, session_id: str, messages: list[dict[str, str]]) -> None:
        """Extract and store memories from a turn (best-effort)."""


class Mem0LongTermMemoryRepository(LongTermMemoryRepository):
    """
    mem0 LTM:
      - vectors  -> OpenSearch (k-NN index)
      - metadata -> PostgreSQL (memory_metadata)
      - LLM/embed -> OpenRouter (models from Settings / .env)
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._memory: Memory | None = None
        self._meta_ready = False

    def _ensure_metadata(self) -> None:
        if self._meta_ready:
            return
        with psycopg.connect(self._settings.postgres_dsn) as conn:
            conn.execute(_METADATA_DDL)
            conn.commit()
        self._meta_ready = True

    def _apply_network_env(self) -> None:
        """OpenRouter needs HTTP(S)_PROXY; OpenSearch must stay on NO_PROXY."""
        s = self._settings
        no_proxy = "127.0.0.1,localhost"
        os.environ["NO_PROXY"] = no_proxy
        os.environ["no_proxy"] = no_proxy
        if s.http_proxy:
            os.environ["HTTP_PROXY"] = s.http_proxy
            os.environ["HTTPS_PROXY"] = s.http_proxy
            os.environ["http_proxy"] = s.http_proxy
            os.environ["https_proxy"] = s.http_proxy
        # mem0 OpenAI embedder reads these; ignore http_client_proxies
        os.environ["OPENAI_API_KEY"] = s.openrouter_api_key
        os.environ["OPENAI_BASE_URL"] = s.openrouter_base_url

    def _build_memory(self) -> Memory:
        s = self._settings
        self._apply_network_env()
        config: dict[str, Any] = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": s.openrouter_model,
                    "api_key": s.openrouter_api_key,
                    "openai_base_url": s.openrouter_base_url,
                    "openrouter_base_url": s.openrouter_base_url,
                    "temperature": 0.1,
                    # gpt-5-nano spends budget on reasoning; keep headroom for tool calls
                    "max_tokens": 4000,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": s.openrouter_embedding_model,
                    "api_key": s.openrouter_api_key,
                    "openai_base_url": s.openrouter_base_url,
                    "embedding_dims": s.embedding_dims,
                },
            },
            "vector_store": {
                "provider": "opensearch",
                "config": {
                    "collection_name": s.opensearch_mem0_index,
                    "host": s.opensearch_host,
                    "port": s.opensearch_port,
                    "user": s.opensearch_user,
                    "password": s.opensearch_password,
                    "embedding_model_dims": s.embedding_dims,
                    "use_ssl": False,
                    "verify_certs": False,
                    "auto_refresh": True,
                },
            },
            "history_db_path": str(s.session_data_dir.parent / "mem0_history.db"),
            "version": "v1.1",
        }
        return Memory.from_config(config)

    @property
    def memory(self) -> Memory:
        if self._memory is None:
            self._ensure_metadata()
            self._memory = self._build_memory()
        return self._memory

    def ensure_ready(self) -> None:
        self._ensure_metadata()
        _ = self.memory

    def _persist_metadata(
        self,
        *,
        memory_id: str,
        user_id: str,
        session_id: str,
        memory_text: str,
        event: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        self._ensure_metadata()
        with psycopg.connect(self._settings.postgres_dsn) as conn:
            conn.execute(
                """
                INSERT INTO memory_metadata
                  (id, user_id, session_id, memory, event, metadata, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (id) DO UPDATE SET
                  user_id = EXCLUDED.user_id,
                  session_id = EXCLUDED.session_id,
                  memory = EXCLUDED.memory,
                  event = EXCLUDED.event,
                  metadata = EXCLUDED.metadata,
                  updated_at = NOW()
                """,
                (
                    memory_id,
                    user_id,
                    session_id,
                    memory_text,
                    event,
                    json.dumps(metadata or {}),
                ),
            )
            conn.commit()

    def _sync_add_results(
        self, session_id: str, user_id: str, result: Any
    ) -> None:
        if not result:
            return
        rows = result.get("results") if isinstance(result, dict) else None
        if not rows:
            return
        for row in rows:
            if not isinstance(row, dict):
                continue
            mid = str(row.get("id") or "")
            if not mid:
                continue
            self._persist_metadata(
                memory_id=mid,
                user_id=user_id,
                session_id=session_id,
                memory_text=str(row.get("memory") or ""),
                event=str(row.get("event") or "add"),
                metadata=row.get("metadata")
                if isinstance(row.get("metadata"), dict)
                else {},
            )

    def fetch(self, session_id: str, query: str) -> str:
        """Search inter-session LTM for the configured user_id (session_id unused for filter)."""
        q = (query or "").strip()
        if not q:
            return ""
        user_id = self._settings.ltm_user_id
        try:
            raw = self.memory.search(
                q, top_k=5, filters={"user_id": user_id}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("mem0 search failed: %s", exc)
            return ""

        results = raw.get("results") if isinstance(raw, dict) else raw
        if not results:
            return ""

        lines: list[str] = []
        for item in results:
            if isinstance(item, dict):
                text = (item.get("memory") or item.get("text") or "").strip()
            else:
                text = str(item).strip()
            if text:
                lines.append(f"- {text}")
        return "\n".join(lines)

    def remember(self, session_id: str, messages: list[dict[str, str]]) -> None:
        """Extract memories for the hardcoded inter-session user_id."""
        if not messages:
            return
        user_id = self._settings.ltm_user_id
        try:
            result = self.memory.add(
                messages,
                user_id=user_id,
                metadata={"session_id": session_id or "", "user_id": user_id},
            )
            self._sync_add_results(session_id or "", user_id, result)
        except Exception as exc:  # noqa: BLE001
            logger.warning("mem0 add failed: %s", exc)


HonchoLongTermMemoryRepository = Mem0LongTermMemoryRepository
