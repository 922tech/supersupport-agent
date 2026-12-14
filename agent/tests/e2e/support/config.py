"""Runtime config from behave -D userdata / env."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse


@dataclass
class E2EConfig:
    llm: str = "mock"  # mock | real
    # Declared OpenRouter model under test (must match harness OPENROUTER_MODEL).
    model: str = ""
    base_url: str = "http://127.0.0.1:8080"
    mock_url: str = "http://127.0.0.1:18080/v1"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ttl_seconds: int = 5
    compress_count: int = 2
    middle_n: int = 4
    context_window_budget: int = 200
    max_overflow_turns: int = 40
    watch_dirs: list[Path] = field(default_factory=list)
    session_data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SESSION_DATA_DIR", "/tmp/ss-qa-sessions")
        )
    )

    @property
    def mock_admin_base(self) -> str:
        """Origin of the mock server (without /v1) for /_mock admin routes."""
        parsed = urlparse(self.mock_url)
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"
        return self.mock_url.rstrip("/").removesuffix("/v1")

    @classmethod
    def from_userdata(cls, userdata) -> E2EConfig:
        llm = (
            userdata.get("llm") or os.environ.get("E2E_LLM") or "mock"
        ).strip().lower()
        model = (
            userdata.get("model")
            or os.environ.get("E2E_MODEL")
            or os.environ.get("OPENROUTER_MODEL")
            or ""
        ).strip()
        base = (
            userdata.get("base_url")
            or os.environ.get("E2E_BASE_URL")
            or "http://127.0.0.1:8080"
        )
        mock = (
            userdata.get("mock_url")
            or os.environ.get("E2E_MOCK_URL")
            or "http://127.0.0.1:18080/v1"
        )
        run_id = (
            userdata.get("run_id")
            or os.environ.get("E2E_RUN_ID")
            or uuid.uuid4().hex[:8]
        )
        ttl = int(
            userdata.get("ttl_seconds")
            or os.environ.get("RESUME_CLAIM_TTL_SECONDS")
            or 5
        )
        compress_count = int(userdata.get("compress_count") or 2)
        middle_n = int(
            userdata.get("middle_n")
            or os.environ.get("E2E_MIDDLE_N")
            or 4
        )
        context_window_budget = int(
            userdata.get("context_window_budget")
            or os.getenv("E2E_CONTEXT_WINDOW_BUDGET", "200")
        )
        max_overflow_turns = int(
            userdata.get("max_overflow_turns")
            or os.environ.get("E2E_MAX_OVERFLOW_TURNS")
            or 40
        )
        session_data_dir = Path(
            userdata.get("session_data_dir")
            or os.environ.get("SESSION_DATA_DIR")
            or f"/tmp/ss-qa-sessions-{run_id}"
        )
        watch = [session_data_dir]
        extra = userdata.get("watch_dirs") or ""
        if extra:
            watch.extend(Path(p) for p in extra.split(":") if p.strip())
        return cls(
            llm=llm,
            model=model,
            base_url=base.rstrip("/"),
            mock_url=mock.rstrip("/"),
            run_id=run_id,
            ttl_seconds=ttl,
            compress_count=compress_count,
            middle_n=middle_n,
            context_window_budget=context_window_budget,
            max_overflow_turns=max_overflow_turns,
            watch_dirs=watch,
            session_data_dir=session_data_dir,
        )
