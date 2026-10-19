"""Knowledge-base Retriever: metadata OR full-text OR knn (any one suffices)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings
from kb.embedding_client import OpenAIEmbeddingClient
from kb.models import RetrievedChunk

logger = logging.getLogger(__name__)


class Retriever(ABC):
    @abstractmethod
    def retrieve(
        self,
        *,
        query: str | None = None,
        metadata: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks. Any one of metadata / full-text / knn is enough."""

    def list_pages(self) -> list[dict[str, str]]:
        """Return unique KB pages (page_name + page_description). Optional override."""
        return []


class OpenSearchKbRetriever(Retriever):
    """Hybrid OR retrieval over the KB index."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenSearch | None = None,
        index: str | None = None,
        embedding_client: OpenAIEmbeddingClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._index = index or self._settings.opensearch_kb_index
        self._embed = embedding_client or OpenAIEmbeddingClient(self._settings)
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

    def retrieve(
        self,
        *,
        query: str | None = None,
        metadata: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        query = (query or "").strip() or None
        metadata = metadata or {}
        if not query and not metadata:
            return []

        if not self._client.indices.exists(index=self._index):
            logger.warning("KB index %s missing — return empty", self._index)
            return []

        should: list[dict[str, Any]] = []

        for key, value in metadata.items():
            if value is None or value == "":
                continue
            field = key if key in ("page_name", "source_path") else f"metadata.{key}"
            if key == "page_description":
                should.append({"match": {"page_description": {"query": str(value)}}})
            else:
                should.append({"term": {field: value}})

        if query:
            should.append(
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["content^2", "page_description", "page_name"],
                    }
                }
            )
            try:
                vec = self._embed.embed(query)
                should.append(
                    {
                        "knn": {
                            "content_embedding": {
                                "vector": vec,
                                "k": top_k,
                            }
                        }
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("knn embed failed, continuing without knn: %s", exc)

        if not should:
            return []

        body = {
            "size": top_k,
            "query": {
                "bool": {
                    "should": should,
                    "minimum_should_match": 1,
                }
            },
        }
        res = self._client.search(index=self._index, body=body)
        out: list[RetrievedChunk] = []
        for hit in res.get("hits", {}).get("hits", []):
            src = hit.get("_source") or {}
            out.append(
                RetrievedChunk(
                    text=src.get("content", ""),
                    metadata=src.get("metadata")
                    or {
                        "page_name": src.get("page_name", ""),
                        "page_description": src.get("page_description", ""),
                        "source_path": src.get("source_path", ""),
                    },
                    score=float(hit.get("_score") or 0.0),
                    chunk_id=src.get("chunk_id", hit.get("_id", "")),
                )
            )
        return out

    def list_pages(self) -> list[dict[str, str]]:
        """List distinct KB pages with short descriptions (for agent catalog)."""
        if not self._client.indices.exists(index=self._index):
            logger.warning("KB index %s missing — return empty page list", self._index)
            return []

        body: dict[str, Any] = {
            "size": 0,
            "aggs": {
                "pages": {
                    "terms": {
                        "field": "page_name",
                        "size": 200,
                        "order": {"_key": "asc"},
                    },
                    "aggs": {
                        "sample": {
                            "top_hits": {
                                "size": 1,
                                "_source": ["page_name", "page_description"],
                            }
                        }
                    },
                }
            },
        }
        res = self._client.search(index=self._index, body=body)
        buckets = (
            (res.get("aggregations") or {}).get("pages") or {}
        ).get("buckets") or []
        out: list[dict[str, str]] = []
        for b in buckets:
            hits = ((b.get("sample") or {}).get("hits") or {}).get("hits") or []
            src = (hits[0].get("_source") if hits else {}) or {}
            name = str(src.get("page_name") or b.get("key") or "").strip()
            if not name:
                continue
            out.append(
                {
                    "page_name": name,
                    "page_description": str(src.get("page_description") or "").strip(),
                }
            )
        return out
