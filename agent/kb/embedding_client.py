"""OpenAI-compatible embedding client (OpenRouter)."""

from __future__ import annotations

import httpx
from openai import OpenAI

from harness.config import Settings, get_settings


class OpenAIEmbeddingClient:
    """Thin wrapper around the official OpenAI SDK pointed at OpenRouter."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        s = self._settings
        self._client = OpenAI(
            api_key=s.openrouter_api_key,
            base_url=s.openrouter_base_url.rstrip("/"),
            http_client=httpx.Client(proxy=s.http_proxy, timeout=120.0),  # type: ignore[arg-type]
            default_headers={
                "HTTP-Referer": "https://supersupport.local",
                "X-Title": "SuperSupport",
            },
        )
        self._model = s.openrouter_embedding_model
        self._dims = s.embedding_dims

    def embed(self, text: str) -> list[float]:
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot embed empty text")
        res = self._client.embeddings.create(model=self._model, input=text)
        vec = list(res.data[0].embedding)
        if len(vec) != self._dims:
            raise RuntimeError(
                f"Expected {self._dims}-d embedding, got {len(vec)}"
            )
        return vec
