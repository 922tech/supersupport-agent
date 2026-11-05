from __future__ import annotations

import logging

import httpx

from harness.config import Settings, get_settings

logger = logging.getLogger(__name__)


class OpenRouterEmbedder:
    """Creates embeddings via OpenRouter (proxied)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def embed(self, text: str) -> list[float]:
        text = (text or "").strip()
        if not text:
            return [0.0] * self._settings.embedding_dims

        base = self._settings.openrouter_base_url.rstrip("/")
        url = f"{base}/embeddings"
        with httpx.Client(proxy=self._settings.http_proxy, timeout=120.0) as client:
            res = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {self._settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "http://localhost:5173",
                    "X-Title": "SuperSupport",
                },
                json={
                    "model": self._settings.openrouter_embedding_model,
                    "input": text,
                },
            )
        if res.status_code >= 400:
            logger.error("embed failed %s: %s", res.status_code, res.text[:500])
            raise RuntimeError(f"Embedding failed: {res.status_code}")
        data = res.json()
        vec = data["data"][0]["embedding"]
        if not isinstance(vec, list):
            raise RuntimeError("Embedding payload is not a list")
        out = [float(x) for x in vec]
        if len(out) != self._settings.embedding_dims:
            raise RuntimeError(
                f"Expected {self._settings.embedding_dims}-d embedding, got {len(out)}"
            )
        return out
