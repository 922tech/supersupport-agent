from __future__ import annotations

import httpx
from langchain_openai import ChatOpenAI

from harness.config import Settings, get_settings


class OpenRouterChatFactory:
    """Builds a ChatOpenAI client pointed at OpenRouter (via HTTP proxy)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def create(
        self,
        *,
        tools: list | None = None,
        model: str | None = None,
        temperature: float = 0.4,
    ) -> ChatOpenAI:
        s = self._settings
        http_client = httpx.Client(proxy=s.http_proxy, timeout=120.0)
        llm = ChatOpenAI(
            api_key=s.openrouter_api_key,
            model=model or s.openrouter_model,
            base_url=s.openrouter_base_url,
            temperature=temperature,
            http_client=http_client,
            default_headers={
                "HTTP-Referer": "http://localhost:5173",
                "X-Title": "SuperSupport",
            },
        )
        if tools:
            return llm.bind_tools(tools)
        return llm

    def create_judge(self) -> ChatOpenAI:
        s = self._settings
        return self.create(model=s.openrouter_judge_model, temperature=0.1)
