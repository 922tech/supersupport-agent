"""Observability facade — exactly one tracing backend at a time.

Select with ``TRACING_BACKEND``:

  - ``langfuse`` — Langfuse SDK (needs LANGFUSE_PUBLIC_KEY / SECRET_KEY)
  - ``phoenix``  — OpenInference → Phoenix OTLP (needs PHOENIX_API_KEY)
  - ``off``      — disabled (default)

Public API:
  observe_turn, observe_context_summary, record_turn_context,
  set_turn_output, flush_async, tracing_enabled, tracing_backend

Back-compat aliases keep old ``langfuse_*`` names working.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

from harness.observability import langfuse_backend as _langfuse
from harness.observability import phoenix_backend as _phoenix

logger = logging.getLogger(__name__)

__all__ = [
    "observe_turn",
    "observe_context_summary",
    "record_turn_context",
    "set_turn_output",
    "flush_async",
    "flush",
    "tracing_enabled",
    "tracing_backend",
    # back-compat
    "langfuse_turn",
    "langfuse_context_summary",
    "langfuse_enabled",
    "flush_langfuse",
    "flush_langfuse_async",
    "make_langfuse_handler",
    "langfuse_invoke_config",
]


def tracing_backend() -> str:
    """Return ``langfuse``, ``phoenix``, or ``off``."""
    raw = (os.getenv("TRACING_BACKEND") or "off").strip().lower()
    if raw in ("", "off", "none", "disabled", "0", "false"):
        return "off"
    if raw in ("langfuse", "phoenix"):
        return raw
    logger.warning("Unknown TRACING_BACKEND=%r; tracing off", raw)
    return "off"


def _active():
    """Configured backend module, or None."""
    choice = tracing_backend()
    if choice == "langfuse":
        if _langfuse.enabled():
            return _langfuse
        logger.warning(
            "TRACING_BACKEND=langfuse but LANGFUSE_PUBLIC_KEY/SECRET_KEY missing"
        )
        return None
    if choice == "phoenix":
        if _phoenix.enabled():
            return _phoenix
        logger.warning(
            "TRACING_BACKEND=phoenix but PHOENIX_API_KEY missing "
            "(or PHOENIX_ENABLED=false)"
        )
        return None
    return None


def tracing_enabled() -> bool:
    return _active() is not None


def _merge_configs(parts: list[dict[str, Any]]) -> dict[str, Any]:
    if not parts:
        return {}
    callbacks: list[Any] = []
    metadata: dict[str, Any] = {}
    run_name = None
    extra: dict[str, Any] = {}
    for cfg in parts:
        if not cfg:
            continue
        cbs = cfg.get("callbacks") or []
        if isinstance(cbs, list):
            callbacks.extend(cbs)
        elif cbs is not None:
            callbacks.append(cbs)
        md = cfg.get("metadata")
        if isinstance(md, dict):
            metadata.update(md)
        if cfg.get("run_name"):
            run_name = cfg["run_name"]
        for k, v in cfg.items():
            if k in {"callbacks", "metadata", "run_name"}:
                continue
            extra[k] = v
    out: dict[str, Any] = dict(extra)
    if callbacks:
        out["callbacks"] = callbacks
    if metadata:
        out["metadata"] = metadata
    if run_name:
        out["run_name"] = run_name
    return out


@contextmanager
def observe_turn(
    *,
    session_id: str,
    user_text: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """One user turn on the selected backend; yields LC config."""
    backend = _active()
    if backend is None:
        yield {}
        return
    tags = tags or ["harness", "turn"]
    with backend.turn(
        session_id=session_id,
        user_text=user_text,
        user_id=user_id,
        tags=tags,
    ) as cfg:
        yield _merge_configs([cfg or {}])


@contextmanager
def observe_context_summary(
    *,
    session_id: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Compression / aux-LLM observation on the selected backend."""
    backend = _active()
    if backend is None:
        yield {}
        return
    tags = tags or ["harness", "context", "compression"]
    with backend.context_summary(
        session_id=session_id,
        user_id=user_id,
        tags=tags,
    ) as cfg:
        yield _merge_configs([cfg or {}])


def record_turn_context(ctx: dict[str, Any]) -> None:
    if not ctx:
        return
    backend = _active()
    if backend is None:
        return
    backend.record_context(ctx)


def set_turn_output(config: dict[str, Any], *, reply: str) -> None:
    backend = _active()
    if backend is None:
        return
    if backend is _langfuse:
        backend.set_output(config, reply=reply)
    else:
        backend.set_output(reply=reply)


def flush() -> None:
    backend = _active()
    if backend is not None:
        backend.flush()


def flush_async() -> None:
    backend = _active()
    if backend is not None:
        backend.flush_async()


# ---- back-compat aliases -------------------------------------------------

langfuse_turn = observe_turn
langfuse_context_summary = observe_context_summary


def langfuse_enabled() -> bool:
    return tracing_backend() == "langfuse" and _langfuse.enabled()


flush_langfuse = flush
flush_langfuse_async = flush_async
make_langfuse_handler = _langfuse.make_handler


def langfuse_invoke_config(
    *,
    session_id: str,
    user_text: str,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Deprecated: prefer observe_turn so multiple invokes share one trace."""
    if not langfuse_enabled():
        return {}
    handler = _langfuse.make_handler(update_trace=False)
    if handler is None:
        return {}
    return {
        "callbacks": [handler],
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_tags": tags or ["harness", "turn"],
            "user_text_preview": (user_text or "")[:200],
        },
        "run_name": "supersupport-turn",
    }
