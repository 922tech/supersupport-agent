"""Process-scoped thread pools for blocking IO (repos, TTS fetch)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_io_executor: ThreadPoolExecutor | None = None


def get_io_executor() -> ThreadPoolExecutor:
    """Lazy singleton used by context.build and live TTS prefetch."""
    global _io_executor
    if _io_executor is None:
        workers = int(os.environ.get("HARNESS_IO_WORKERS", "4") or "4")
        _io_executor = ThreadPoolExecutor(
            max_workers=max(1, workers),
            thread_name_prefix="harness-io",
        )
    return _io_executor
