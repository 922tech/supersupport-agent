"""Langfuse tracing helpers for the harness (keys from env).

One user turn -> one Langfuse trace. Graph plumbing (__start__, ChannelWrite, …)
is filtered out so traces stay LLM/tool-centric (same idea as azm builder demo).
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

# LangGraph / LangChain noise we do not want as Langfuse observations.
_NOISY_CHAIN_NAMES = frozenset(
    {
        "__start__",
        "__end__",
        "ChannelWrite",
        "ChannelRead",
        "Branch",
        "RunnableSequence",
        "RunnableParallel",
        "RunnableLambda",
        "RunnableAssign",
        "RunnablePassthrough",
        "_route",
        "LangGraph",
    }
)


def langfuse_enabled() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )


def _is_noisy_chain_name(name: str) -> bool:
    n = (name or "").strip()
    if not n:
        return True
    if n in _NOISY_CHAIN_NAMES:
        return True
    if n.startswith("Channel") or n.startswith("_"):
        return True
    # LangGraph internal write nodes often look like "agent:..." or "[...]"
    if n.startswith("[") and n.endswith("]"):
        return True
    return False


def make_langfuse_handler(
    *,
    update_trace: bool = False,
    trace_context: dict[str, str] | None = None,
):
    """Return a filtering LangChain CallbackHandler, or None if not configured."""
    if not langfuse_enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse handler unavailable: %s", exc)
        return None

    class CleanLangfuseHandler(CallbackHandler):
        """Skip LangGraph plumbing spans; keep LLM, tools, and real node names."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._passthrough_runs: set[UUID] = set()

        def on_chain_start(
            self,
            serialized: Optional[dict[str, Any]],
            inputs: dict[str, Any],
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            tags: Optional[list[str]] = None,
            metadata: Optional[dict[str, Any]] = None,
            **kwargs: Any,
        ) -> Any:
            name = self.get_langchain_run_name(serialized, **kwargs)
            if _is_noisy_chain_name(name):
                # Children attach to the same parent observation (no new span).
                self._child_to_parent_run_id_map[run_id] = parent_run_id
                parent_obs = self._get_parent_observation(parent_run_id)
                # Only passthrough when parent is a real observation, not the client root.
                if parent_obs is not self.client:
                    self.runs[run_id] = parent_obs  # type: ignore[assignment]
                    self._passthrough_runs.add(run_id)
                return None
            return super().on_chain_start(
                serialized,
                inputs,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
                **kwargs,
            )

        def on_chain_end(
            self,
            outputs: dict[str, Any],
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
        ) -> Any:
            if run_id in self._passthrough_runs:
                self._passthrough_runs.discard(run_id)
                self.runs.pop(run_id, None)
                self._child_to_parent_run_id_map.pop(run_id, None)
                return None
            return super().on_chain_end(
                outputs,
                run_id=run_id,
                parent_run_id=parent_run_id,
                **kwargs,
            )

        def on_chain_error(
            self,
            error: BaseException,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            tags: Optional[list[str]] = None,
            **kwargs: Any,
        ) -> None:
            if run_id in self._passthrough_runs:
                self._passthrough_runs.discard(run_id)
                self.runs.pop(run_id, None)
                self._child_to_parent_run_id_map.pop(run_id, None)
                return None
            return super().on_chain_error(
                error,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                **kwargs,
            )

    try:
        return CleanLangfuseHandler(
            update_trace=update_trace,
            trace_context=trace_context,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse CleanLangfuseHandler init failed: %s", exc)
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
    trace_id = Langfuse.create_trace_id()

    with client.start_as_current_observation(
        as_type="agent",
        name="supersupport-turn",
        trace_context={"trace_id": trace_id},
        input=turn_input,
        metadata={"session_id": session_id},
    ) as root:
        handler = make_langfuse_handler(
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
            # Langfuse SDK exports on its background thread; do not block the
            # turn path with client.flush(). Keep flush_langfuse() for shutdown.
            pass


def record_turn_context(ctx: dict[str, Any]) -> None:
    """Attach ContextManager modules to the current Langfuse turn (not graph input)."""
    if not langfuse_enabled() or not ctx:
        return
    try:
        from langfuse import get_client

        client = get_client()
        payload = {
            "user_md": (ctx.get("user_md") or "")[:2000],
            "agent_md": (ctx.get("agent_md") or "")[:2000],
            "ltm": (ctx.get("ltm") or "")[:2000],
            "start_turns": (ctx.get("start_turns") or "")[:1500],
            "compressed": (ctx.get("compressed") or "")[:800],
            "middle_turns": (ctx.get("middle_turns") or "")[:1500],
            "tail_turns": (ctx.get("tail_turns") or "")[:2000],
            "datetime_line": ctx.get("datetime_line") or "",
            "was_compressed": bool(ctx.get("was_compressed")),
            "user_text": (ctx.get("user_text") or "")[:500],
        }
        with client.start_as_current_observation(
            as_type="span",
            name="context",
            input=payload,
            metadata={
                "has_user_md": bool((ctx.get("user_md") or "").strip()),
                "has_agent_md": bool((ctx.get("agent_md") or "").strip()),
                "has_ltm": bool((ctx.get("ltm") or "").strip()),
            },
        ) as span:
            span.update(
                output={
                    "has_user_md": bool((ctx.get("user_md") or "").strip()),
                    "has_agent_md": bool((ctx.get("agent_md") or "").strip()),
                    "has_ltm": bool((ctx.get("ltm") or "").strip()),
                }
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse record_turn_context failed: %s", exc)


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
