from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import os

# mem0 ships PostHog telemetry; disable before Memory is constructed.
os.environ.setdefault("MEM0_TELEMETRY", "false")

from mem0 import Memory

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LongTermMemoryRepository(ABC):
    def ensure_ready(self) -> None:
        """Optional warmup (indexes, schema)."""

    @abstractmethod
    def fetch(
        self, session_id: str, query: str, *, user_id: str = ""
    ) -> str:
        """Return LTM snippets for this turn, or empty string if unavailable."""

    @abstractmethod
    def remember(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        *,
        user_id: str = "",
    ) -> None:
        """Extract and store memories from a turn (best-effort)."""


class Mem0LongTermMemoryRepository(LongTermMemoryRepository):
    """
    mem0 LTM:
      - vectors (+ payload metadata) -> OpenSearch
      - mem0 history                 -> local SQLite (history_db_path)
      - LLM/embed                   -> OpenRouter

    Fact-extraction uses OPENROUTER_LTM_MODEL (not the main SuperSupport model).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._memory: Memory | None = None

    def _apply_network_env(self) -> None:
        """OpenRouter needs HTTP(S)_PROXY; OpenSearch must stay on NO_PROXY."""
        s = self._settings
        existing = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for host in (
            "127.0.0.1",
            "localhost",
            (s.opensearch_host or "").strip(),
            "opensearch",
            "host.docker.internal",
        ):
            if host and host not in parts:
                parts.append(host)
        no_proxy = ",".join(parts)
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
        # Prefer a small/fast model for fact extraction — main agent model (e.g. gpt-5)
        # is slow and can yield empty extraction under tool/reasoning pressure.
        ltm_model = s.openrouter_ltm_model
        config: dict[str, Any] = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": ltm_model,
                    "api_key": s.openrouter_api_key,
                    "openai_base_url": s.openrouter_base_url,
                    "openrouter_base_url": s.openrouter_base_url,
                    "temperature": 0.1,
                    "max_tokens": 2000,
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
        logger.info(
            "mem0 client: index=%s host=%s:%s ltm_model=%s",
            s.opensearch_mem0_index,
            s.opensearch_host,
            s.opensearch_port,
            ltm_model,
        )
        return Memory.from_config(config)

    @property
    def memory(self) -> Memory:
        if self._memory is None:
            self._memory = self._build_memory()
        return self._memory

    def ensure_ready(self) -> None:
        _ = self.memory

    def fetch(
        self, session_id: str, query: str, *, user_id: str = ""
    ) -> str:
        """Search inter-session LTM scoped to user_id (session_id unused for filter)."""
        q = (query or "").strip()
        if not q:
            return ""
        uid = (user_id or "").strip()
        if not uid:
            return ""
        try:
            raw = self.memory.search(
                q, top_k=5, filters={"user_id": uid}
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

    def remember(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        *,
        user_id: str = "",
    ) -> None:
        """Extract memories for the given user_id."""
        if not messages:
            logger.info("mem0 remember skipped: empty messages session=%s", session_id)
            return
        uid = (user_id or "").strip()
        if not uid:
            logger.info("mem0 remember skipped: empty user_id session=%s", session_id)
            return
        try:
            result = self.memory.add(
                messages,
                user_id=uid,
                metadata={"session_id": session_id or "", "user_id": uid},
            )
            rows = result.get("results") if isinstance(result, dict) else None
            n = len(rows) if isinstance(rows, list) else 0
            logger.info(
                "mem0 remember ok user=%s session=%s in_msgs=%d extracted=%d",
                uid,
                session_id,
                len(messages),
                n,
            )
            if n == 0:
                logger.info(
                    "mem0 extracted 0 memories (model may have found nothing durable) session=%s",
                    session_id,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("mem0 add failed session=%s: %s", session_id, exc)


HonchoLongTermMemoryRepository = Mem0LongTermMemoryRepository
