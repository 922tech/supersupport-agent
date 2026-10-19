"""Langfuse tracing helpers for the harness (keys from env)."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger(__name__)


def langfuse_enabled() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )


def make_langfuse_handler(*, update_trace: bool = False):
    """Return a LangChain CallbackHandler, or None if Langfuse is not configured."""
    if not langfuse_enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler

        # update_trace=True on the root graph run so the Langfuse trace gets I/O.
        return CallbackHandler(update_trace=update_trace)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse handler unavailable: %s", exc)
        return None


@contextmanager
def langfuse_turn(
    *,
    session_id: str,
    user_text: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """One observation + callback config for a full agent turn (LLM + tools).

    Yields a LangGraph/LangChain ``config`` dict. Nested LLM/tool calls must
    forward this config (or LangGraph will propagate it to nodes that accept it).
    """
    if not langfuse_enabled():
        yield {}
        return

    try:
        from langfuse import get_client
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse client unavailable: %s", exc)
        yield {}
        return

    client = get_client()
    handler = make_langfuse_handler(update_trace=True)
    tags = tags or ["harness", "turn"]
    config: dict[str, Any] = {
        "callbacks": [handler] if handler is not None else [],
        "run_name": "supersupport-turn",
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_user_id": user_id or "",
            "langfuse_tags": tags,
        },
    }

    with client.start_as_current_observation(
        as_type="span",
        name="supersupport-turn",
        input={"session_id": session_id, "user_text": user_text},
        metadata={"session_id": session_id},
    ) as root:
        try:
            root.update_trace(
                name="supersupport-turn",
                session_id=session_id,
                user_id=user_id,
                tags=tags,
                input={"user_text": user_text, "session_id": session_id},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse update_trace failed: %s", exc)

        try:
            yield config
        except Exception as exc:
            try:
                root.update_trace(output={"error": str(exc)})
                root.update(output={"error": str(exc)}, level="ERROR")
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            flush_langfuse()


def set_turn_output(config: dict[str, Any], *, reply: str) -> None:
    """Best-effort: attach final reply onto the current Langfuse trace."""
    if not langfuse_enabled() or not config:
        return
    try:
        from langfuse import get_client

        client = get_client()
        client.update_current_span(output={"reply": reply})
        client.update_current_trace(output={"reply": reply})
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse set_turn_output failed: %s", exc)


def flush_langfuse() -> None:
    if not langfuse_enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse flush failed: %s", exc)


# Back-compat for any callers still using the old helper name.
def langfuse_invoke_config(
    *,
    session_id: str,
    user_text: str,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    handler = make_langfuse_handler(update_trace=True)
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
