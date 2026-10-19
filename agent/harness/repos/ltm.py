from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any

from mem0 import Memory

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)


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
      - vectors (+ payload metadata) -> OpenSearch
      - mem0 history                 -> local SQLite (history_db_path)
      - LLM/embed                   -> OpenRouter (models from Settings / .env)

    Do not dual-write metadata by hand — mem0 stores it on add/search.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._memory: Memory | None = None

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
            self._memory = self._build_memory()
        return self._memory

    def ensure_ready(self) -> None:
        _ = self.memory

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
            self.memory.add(
                messages,
                user_id=user_id,
                metadata={"session_id": session_id or "", "user_id": user_id},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("mem0 add failed: %s", exc)


HonchoLongTermMemoryRepository = Mem0LongTermMemoryRepository
