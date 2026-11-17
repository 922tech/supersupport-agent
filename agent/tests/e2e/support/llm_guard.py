"""Detect mock-LLM fingerprints so @real cannot silently pass on mock."""

from __future__ import annotations

import re
from urllib.parse import urlparse

_MOCK_REPLY = re.compile(r"^ok turn \d+$", re.IGNORECASE)


def looks_like_mock_reply(reply: str) -> bool:
    return bool(_MOCK_REPLY.match((reply or "").strip()))


def openrouter_base_looks_like_mock(base_url: str) -> bool:
    """True when OPENROUTER_BASE_URL points at the local e2e mock."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    p = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (p.hostname or "").lower()
    port = p.port
    if host in ("127.0.0.1", "localhost") and port == 18080:
        return True
    return False


def assert_real_llm_not_mock(*, reply: str = "", openrouter_base_url: str = "") -> None:
    if openrouter_base_url and openrouter_base_looks_like_mock(openrouter_base_url):
        raise AssertionError(
            "OPENROUTER_BASE_URL points at the e2e mock "
            f"({openrouter_base_url!r}). Point the harness at live OpenRouter "
            "before running @real."
        )
    if reply and looks_like_mock_reply(reply):
        raise AssertionError(
            f"assistant reply looks like the e2e mock ({reply!r}). "
            "Harness is still on mock OpenAI — not a real-model run."
        )


def resolve_openrouter_base_url() -> str:
    """Prefer process env, else agent/.env (uvicorn --reload often omits exports)."""
    import os
    from pathlib import Path

    got = (os.environ.get("OPENROUTER_BASE_URL") or "").strip()
    if got:
        return got
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("OPENROUTER_BASE_URL=") and not s.startswith("#"):
                return s.split("=", 1)[1].strip().strip("\"'")
    return ""

