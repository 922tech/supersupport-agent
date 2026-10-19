"""Embedder interface + OpenSearch-backed implementation."""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from typing import Any

from opensearchpy import OpenSearch

from harness.config import Settings, get_settings
from kb.embedding_client import OpenAIEmbeddingClient
from kb.models import Chunk

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Embeds chunk text and persists vectors + metadata into the vector DB."""

    @abstractmethod
    def ensure_ready(self) -> None:
        """Create index / collections if missing."""

    @abstractmethod
    def embed_and_store(self, chunk: Chunk) -> Chunk:
        """Embed chunk.text, attach vector, upsert into vectordb with metadata."""


class OpenSearchEmbedder(Embedder):
    """OpenAI SDK embeddings (via OpenRouter) + OpenSearch knn index."""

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
        self._ready = False

    def ensure_ready(self) -> None:
        if self._ready:
            return
        if not self._client.indices.exists(index=self._index):
            self._client.indices.create(index=self._index, body=self._index_body())
            logger.info("Created KB index %s", self._index)
        else:
            logger.info("KB index %s already exists", self._index)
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
                    "chunk_id": {"type": "keyword"},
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
                    "page_name": {"type": "keyword"},
                    "page_description": {"type": "text"},
                    "source_path": {"type": "keyword"},
                    "metadata": {"type": "object", "enabled": True},
                }
            },
        }

    def embed_and_store(self, chunk: Chunk) -> Chunk:
        self.ensure_ready()
        chunk_id = chunk.chunk_id or str(uuid.uuid4())
        embedding = self._embed.embed(chunk.text)
        meta = dict(chunk.metadata or {})
        doc = {
            "chunk_id": chunk_id,
            "content": chunk.text,
            "content_embedding": embedding,
            "page_name": meta.get("page_name", ""),
            "page_description": meta.get("page_description", ""),
            "source_path": meta.get("source_path", ""),
            "metadata": meta,
        }
        self._client.index(index=self._index, id=chunk_id, body=doc, refresh=True)
        chunk.chunk_id = chunk_id
        chunk.embedding = embedding
        return chunk
