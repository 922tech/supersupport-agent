"""Langfuse tracing helpers for the harness (keys from env).

One user turn -> one Langfuse trace. LangChain/LangGraph roots nest under that
trace via an explicit trace_context (CallbackHandler does not inherit OTEL
context on its own).
"""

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


def make_langfuse_handler(
    *,
    update_trace: bool = False,
    trace_context: dict[str, str] | None = None,
):
    """Return a LangChain CallbackHandler, or None if Langfuse is not configured."""
    if not langfuse_enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler(
            update_trace=update_trace,
            trace_context=trace_context,
        )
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
    """One observation + callback config for a full agent turn (LLM + tools + judge).

    Yields a LangGraph/LangChain ``config`` dict. Nested LLM/tool calls must
    forward this config so they share the same trace.
    """
    if not langfuse_enabled():
        yield {}
        return

    try:
        from langfuse import Langfuse, get_client, propagate_attributes
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse client unavailable: %s", exc)
        yield {}
        return

    client = get_client()
    tags = tags or ["harness", "turn"]
    turn_input = {"user_text": user_text, "session_id": session_id}
    # Pin one trace id for the whole turn so every LangChain root (graph
    # invoke, judge, fallback) lands in the same timeline — CallbackHandler
    # otherwise opens a new trace per root run.
    trace_id = Langfuse.create_trace_id()

    with client.start_as_current_observation(
        as_type="agent",
        name="supersupport-turn",
        trace_context={"trace_id": trace_id},
        input=turn_input,
        metadata={"session_id": session_id},
    ) as root:
        handler = make_langfuse_handler(
            # Keep trace name/input/output owned by this turn wrapper.
            update_trace=False,
            trace_context={
                "trace_id": trace_id,
                "parent_span_id": root.id,
            },
        )
        config: dict[str, Any] = {
            "callbacks": [handler] if handler is not None else [],
            "run_name": "supersupport-react",
            "metadata": {
                "langfuse_session_id": session_id,
                "langfuse_user_id": user_id or "",
                "langfuse_tags": tags,
            },
        }

        try:
            with propagate_attributes(
                trace_name="supersupport-turn",
                session_id=session_id,
                user_id=user_id,
                tags=tags,
                metadata={"session_id": session_id},
            ):
                try:
                    root.update_trace(
                        name="supersupport-turn",
                        session_id=session_id,
                        user_id=user_id,
                        tags=tags,
                        input=turn_input,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse update_trace failed: %s", exc)

                try:
                    yield config
                except Exception as exc:
                    try:
                        root.update(output={"error": str(exc)}, level="ERROR")
                        root.update_trace(output={"error": str(exc)})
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
    """Deprecated: prefer langfuse_turn so multiple invokes share one trace."""
    handler = make_langfuse_handler(update_trace=False)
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
