"""LLM provider classification / nonstandard warn."""

from __future__ import annotations

import logging

from harness.config import classify_llm_provider, warn_if_nonstandard_llm_provider


def test_classify_openrouter_and_openai() -> None:
    assert classify_llm_provider("https://openrouter.ai/api/v1") == "openrouter"
    assert classify_llm_provider("https://api.openai.com/v1") == "openai"
    assert classify_llm_provider("https://api.together.xyz/v1") == "other"


def test_warn_only_for_other(caplog, monkeypatch) -> None:
    from harness import config as cfg

    class _S:
        openrouter_base_url = "https://api.together.xyz/v1"

    monkeypatch.setattr(cfg, "get_settings", lambda: _S())
    with caplog.at_level(logging.WARNING, logger="harness.config"):
        warn_if_nonstandard_llm_provider(_S())  # type: ignore[arg-type]
    assert any("not OpenRouter or OpenAI" in r.message for r in caplog.records)


def test_no_warn_for_openrouter(caplog) -> None:
    class _S:
        openrouter_base_url = "https://openrouter.ai/api/v1"

    with caplog.at_level(logging.WARNING, logger="harness.config"):
        warn_if_nonstandard_llm_provider(_S())  # type: ignore[arg-type]
    assert not any("not OpenRouter or OpenAI" in r.message for r in caplog.records)
