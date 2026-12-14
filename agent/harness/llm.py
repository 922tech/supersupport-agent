from __future__ import annotations

from typing import Any, Mapping

import httpx
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from harness.config import Settings, get_settings


class TurnLlmConfig(BaseModel):
    """Per-turn OpenAI-compatible chat model override. Ephemeral — never persisted."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "examples": [
                {
                    "model": "openai/gpt-4o",
                    "base_url": "https://openrouter.ai/api/v1",
                    "secret": "sk-or-ephemeral",
                    "temperature": 0.2,
                    "timeout": 60.0,
                },
                {
                    "model": "gpt-4.1-mini",
                    "base_url": "https://api.openai.com/v1",
                    "secret": "sk-proj-ephemeral",
                    "top_p": 0.9,
                    "max_tokens": 2048,
                    "extra_body": {"reasoning": {"effort": "low"}},
                },
                {
                    "model": "qwen/qwen3-32b",
                    "base_url": "https://openrouter.ai/api/v1",
                    "secret": "sk-or-ephemeral",
                    "enable_thinking": False,
                },
            ]
        },
    )

    model: str = Field(
        description="OpenAI-compatible model id (e.g. `openai/gpt-4o`).",
        examples=["openai/gpt-4o", "gpt-4.1-mini"],
    )
    base_url: str = Field(
        description="OpenAI-compatible API base URL (no trailing slash required).",
        examples=["https://openrouter.ai/api/v1", "https://api.openai.com/v1"],
    )
    secret: str = Field(
        description=(
            "API key / bearer secret for this call. Ephemeral — never written to "
            "session config, history, or checkpoint."
        ),
        examples=["sk-or-ephemeral"],
    )
    timeout: float | None = Field(
        default=None,
        ge=1.0,
        description="HTTP timeout seconds for the model client. Omit → server default.",
        examples=[60.0],
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Omit → harness/client default.",
        examples=[0.2],
    )
    top_p: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling. Omit → harness/client default.",
        examples=[0.9],
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Max completion tokens. Omit → provider default.",
        examples=[2048],
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        description="Presence penalty. Omit → provider default.",
    )
    frequency_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        description="Frequency penalty. Omit → provider default.",
    )
    extra_body: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional extra OpenAI-compatible request body fields "
            "(provider-specific, e.g. reasoning effort)."
        ),
        examples=[{"reasoning": {"effort": "low"}}],
    )
    enable_thinking: bool | None = Field(
        default=None,
        description=(
            "When set, merges into extra_body as "
            "`chat_template_kwargs.enable_thinking` (Qwen/vLLM-style thinking switch). "
            "Explicit value wins over a conflicting key already in extra_body."
        ),
        examples=[False, True],
    )

    @field_validator("secret")
    @classmethod
    def _secret_nonempty(cls, v: str) -> str:
        if not str(v or "").strip():
            raise ValueError("llm.secret is required")
        return str(v)

    @field_validator("model", "base_url")
    @classmethod
    def _strip_required(cls, v: str) -> str:
        s = str(v or "").strip()
        if not s:
            raise ValueError("required")
        return s


    def normalized(self) -> TurnLlmConfig:
        model = (self.model or "").strip()
        base_url = (self.base_url or "").strip().rstrip("/")
        secret = self.secret if self.secret is not None else ""
        if not model:
            raise ValueError("llm.model is required")
        if not base_url:
            raise ValueError("llm.base_url is required")
        if not str(secret).strip():
            raise ValueError("llm.secret is required")
        extra = dict(self.extra_body or {})
        if self.enable_thinking is not None:
            ctk = dict(extra.get("chat_template_kwargs") or {})
            if not isinstance(ctk, dict):
                ctk = {}
            ctk["enable_thinking"] = bool(self.enable_thinking)
            extra["chat_template_kwargs"] = ctk
        return self.model_copy(
            update={
                "model": model,
                "base_url": base_url,
                "secret": str(secret),
                "extra_body": extra or None,
                "enable_thinking": self.enable_thinking,
            }
        )

    @classmethod
    def from_mapping(cls, data: Any | None) -> TurnLlmConfig | None:
        if data is None:
            return None
        if isinstance(data, TurnLlmConfig):
            return data.normalized()
        if isinstance(data, Mapping):
            return cls.model_validate(dict(data)).normalized()
        raise ValueError("llm must be an object")


class OpenRouterChatFactory:
    """Builds a ChatOpenAI client (OpenRouter by default, or per-turn override)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def create(
        self,
        *,
        tools: list | None = None,
        model: str | None = None,
        temperature: float = 0.4,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        turn_llm: TurnLlmConfig | None = None,
    ) -> Any:
        s = self._settings
        cfg = turn_llm.normalized() if turn_llm is not None else None
        if cfg is not None:
            model = cfg.model
            base_url = cfg.base_url
            api_key = cfg.secret
            if cfg.timeout is not None:
                timeout = float(cfg.timeout)
            if cfg.temperature is not None:
                temperature = float(cfg.temperature)
            if cfg.top_p is not None:
                top_p = float(cfg.top_p)
            if cfg.max_tokens is not None:
                max_tokens = int(cfg.max_tokens)
            if cfg.presence_penalty is not None:
                presence_penalty = float(cfg.presence_penalty)
            if cfg.frequency_penalty is not None:
                frequency_penalty = float(cfg.frequency_penalty)
            if cfg.extra_body:
                extra_body = dict(cfg.extra_body)

        to = float(timeout) if timeout is not None else 120.0
        http_client = httpx.Client(proxy=(s.http_proxy or None), timeout=to)
        kwargs: dict[str, Any] = {
            "api_key": SecretStr(api_key if api_key is not None else s.openrouter_api_key),
            "model": model or s.openrouter_model,
            "base_url": base_url or s.openrouter_base_url,
            "temperature": temperature,
            "http_client": http_client,
            "stream_usage": True,
            "timeout": to,
            "default_headers": {
                "HTTP-Referer": "http://localhost:5173",  # TODO: drop this
                "X-Title": "SuperSupport",
            },
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if presence_penalty is not None:
            kwargs["presence_penalty"] = presence_penalty
        if frequency_penalty is not None:
            kwargs["frequency_penalty"] = frequency_penalty
        if extra_body:
            kwargs["extra_body"] = dict(extra_body)
        llm = ChatOpenAI(**kwargs)
        if tools:
            return llm.bind_tools(tools)
        return llm

    def create_judge(self) -> Any:
        s = self._settings
        return self.create(model=s.openrouter_judge_model, temperature=0.1)
