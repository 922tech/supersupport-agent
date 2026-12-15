"""Langfuse observability backend."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from uuid import UUID

from harness.observability._noise import is_noisy_chain_name

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )


def make_handler(
    *,
    update_trace: bool = False,
    trace_context: dict[str, str] | None = None,
):
    """Return a filtering LangChain CallbackHandler, or None if not configured."""
    if not enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse handler unavailable: %s", exc)
        return None

    class CleanLangfuseHandler(CallbackHandler):
        """Skip LangGraph plumbing spans; keep LLM, tools, and real node names.

        Spans are recorded synchronously; OTEL batches export in the background.
        We only force-flush once at turn end (see backend turn / set_output).
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._passthrough_runs: set[UUID] = set()

        def _log(self, kind: str, name: str, detail: str = "") -> None:
            msg = f"[langfuse] {kind}: {name}"
            if detail:
                msg = f"{msg} | {detail}"
            logger.info(msg)

        def on_chat_model_start(
            self,
            serialized: Optional[dict[str, Any]],
            messages: list,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            tags: Optional[list[str]] = None,
            metadata: Optional[dict[str, Any]] = None,
            **kwargs: Any,
        ) -> Any:
            name = self.get_langchain_run_name(serialized, **kwargs)
            n_msgs = (
                len(messages[0])
                if messages and isinstance(messages[0], list)
                else len(messages or [])
            )
            self._log("llm_start", name or "ChatModel", f"messages={n_msgs}")
            out = super().on_chat_model_start(
                serialized,
                messages,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
                **kwargs,
            )
            return out

        def on_chat_model_end(
            self,
            response: Any,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
        ) -> Any:
            gens = getattr(response, "generations", None) or []
            preview = ""
            try:
                if gens and gens[0]:
                    msg = getattr(gens[0][0], "message", None) or gens[0][0]
                    content = getattr(msg, "content", "") or ""
                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if tool_calls:
                        names = [
                            (
                                tc.get("name")
                                if isinstance(tc, dict)
                                else getattr(tc, "name", "")
                            )
                            for tc in tool_calls
                        ]
                        preview = f"tool_calls={names}"
                    else:
                        preview = f"chars={len(str(content))}"
            except Exception:  # noqa: BLE001
                preview = ""
            self._log("llm_end", "ChatModel", preview)
            out = super().on_chat_model_end(  # type: ignore[misc]
                response,
                run_id=run_id,
                parent_run_id=parent_run_id,
                **kwargs,
            )
            return out

        def on_llm_start(
            self,
            serialized: Optional[dict[str, Any]],
            prompts: list[str],
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            tags: Optional[list[str]] = None,
            metadata: Optional[dict[str, Any]] = None,
            **kwargs: Any,
        ) -> Any:
            name = self.get_langchain_run_name(serialized, **kwargs)
            self._log("llm_start", name or "LLM", f"prompts={len(prompts or [])}")
            out = super().on_llm_start(
                serialized,
                prompts,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
                **kwargs,
            )
            return out

        def on_llm_end(
            self,
            response: Any,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
        ) -> Any:
            self._log("llm_end", "LLM")
            out = super().on_llm_end(
                response,
                run_id=run_id,
                parent_run_id=parent_run_id,
                **kwargs,
            )
            return out

        def on_tool_start(
            self,
            serialized: Optional[dict[str, Any]],
            input_str: str,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            tags: Optional[list[str]] = None,
            metadata: Optional[dict[str, Any]] = None,
            inputs: Optional[dict[str, Any]] = None,
            **kwargs: Any,
        ) -> Any:
            name = self.get_langchain_run_name(serialized, **kwargs)
            preview = (input_str or str(inputs or ""))[:180].replace("\n", " ")
            self._log("tool_start", name or "tool", preview)
            out = super().on_tool_start(
                serialized,
                input_str,
                run_id=run_id,
                parent_run_id=parent_run_id,
                tags=tags,
                metadata=metadata,
                inputs=inputs,
                **kwargs,
            )
            return out

        def on_tool_end(
            self,
            output: Any,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
        ) -> Any:
            preview = str(output)[:180].replace("\n", " ")
            self._log(
                "tool_end",
                "tool",
                f"out_chars={len(str(output))} {preview}",
            )
            out = super().on_tool_end(
                output,
                run_id=run_id,
                parent_run_id=parent_run_id,
                **kwargs,
            )
            return out

        def on_tool_error(
            self,
            error: BaseException,
            *,
            run_id: UUID,
            parent_run_id: Optional[UUID] = None,
            **kwargs: Any,
        ) -> Any:
            self._log("tool_error", "tool", str(error)[:200])
            out = super().on_tool_error(
                error,
                run_id=run_id,
                parent_run_id=parent_run_id,
                **kwargs,
            )
            return out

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
            if is_noisy_chain_name(name):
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
        # Langfuse v3 CallbackHandler only accepts public_key + trace_context
        # (update_trace was removed — passing it yields zero nested LLM/tool spans).
        kwargs: dict[str, Any] = {}
        if trace_context:
            kwargs["trace_context"] = trace_context
        return CleanLangfuseHandler(**kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse CleanLangfuseHandler init failed: %s", exc)
        return None


@contextmanager
def turn(
    *,
    session_id: str,
    user_text: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
    turn_config: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """One observation + callback config for a full agent turn (LLM + tools + judge).

    Yields a LangGraph/LangChain ``config`` dict. Nested LLM/tool calls must
    forward this config so they share the same trace.
    """
    if not enabled():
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
    turn_cfg = dict(turn_config or {})
    turn_input: dict[str, Any] = {
        "user_text": user_text,
        "session_id": session_id,
        "turn_config": turn_cfg,
    }
    trace_id = Langfuse.create_trace_id()

    with client.start_as_current_observation(
        as_type="agent",
        name="supersupport-turn",
        trace_context={"trace_id": trace_id},
        input=turn_input,
        metadata={"session_id": session_id, "turn_config": turn_cfg},
    ) as root:
        handler = make_handler(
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
                "turn_config": turn_cfg,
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
                    root.set_trace_io(input=turn_input)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse set_trace_io failed: %s", exc)

                try:
                    yield config
                except Exception as exc:
                    try:
                        root.update(output={"error": str(exc)}, level="ERROR")
                        root.set_trace_io(output={"error": str(exc)})
                    except Exception:  # noqa: BLE001
                        pass
                    raise
        finally:
            # Single force-flush after the turn (spans recorded sync above).
            flush_async()


def record_context(ctx: dict[str, Any]) -> None:
    """Attach ContextManager modules to the current Langfuse turn (not graph input)."""
    if not enabled() or not ctx:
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
        # Flush deferred to turn end — avoid mid-turn OTLP force_flush.
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse record_turn_context failed: %s", exc)


@contextmanager
def context_summary(
    *,
    session_id: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Dedicated Langfuse trace/config for context compression LLM calls."""
    if not enabled():
        yield {}
        return

    try:
        from langfuse import Langfuse, get_client, propagate_attributes
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse client unavailable for context summary: %s", exc)
        yield {}
        return

    client = get_client()
    tags = tags or ["harness", "context", "compression"]
    sid = (session_id or "").strip()
    trace_id = Langfuse.create_trace_id()
    payload = {
        "session_id": sid,
        "phase": "context_summary",
    }

    with client.start_as_current_observation(
        as_type="agent",
        name="supersupport-context-summary",
        trace_context={"trace_id": trace_id},
        input=payload,
        metadata={"session_id": sid, "phase": "context_summary"},
    ) as root:
        handler = make_handler(
            update_trace=False,
            trace_context={
                "trace_id": trace_id,
                "parent_span_id": root.id,
            },
        )
        config: dict[str, Any] = {
            "callbacks": [handler] if handler is not None else [],
            "run_name": "context-summary",
            "metadata": {
                "langfuse_session_id": sid,
                "langfuse_user_id": user_id or "",
                "langfuse_tags": tags,
                "phase": "context_summary",
            },
        }

        try:
            with propagate_attributes(
                trace_name="supersupport-context-summary",
                session_id=sid,
                user_id=user_id,
                tags=tags,
                metadata={"session_id": sid, "phase": "context_summary"},
            ):
                try:
                    root.set_trace_io(input=payload)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Langfuse set_trace_io failed (context summary): %s", exc)
                yield config
        except Exception as exc:
            try:
                root.update(output={"error": str(exc)}, level="ERROR")
                root.set_trace_io(output={"error": str(exc)})
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            flush_async()


def set_output(config: dict[str, Any], *, reply: str) -> None:
    """Best-effort: attach final reply onto the current Langfuse trace."""
    if not enabled() or not config:
        return
    try:
        from langfuse import get_client

        client = get_client()
        payload = {"reply": reply}
        try:
            client.update_current_span(output=payload)
        except Exception:  # noqa: BLE001
            pass
        # v3: use set_current_trace_io (update_current_trace was removed).
        try:
            client.set_current_trace_io(output=payload)
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse set_turn_output failed: %s", exc)
    # Flush happens in turn finally — avoid a second force_flush.


@contextmanager
def bridge_call(
    *,
    phase: str,
    agent_id: str = "",
    session_id: str = "",
    round: int = 1,
    execution: str = "jit",
    inputs: dict | None = None,
):
    """Nest a tool observation under the current Langfuse turn span."""
    name = f"bridge.{phase or 'call'}"
    logger.info(
        "langfuse bridge_call span=%s agent_id=%s session_id=%s",
        name,
        agent_id,
        session_id,
    )
    noop = {"set_output": lambda _payload: None}
    if not enabled():
        yield noop
        return
    try:
        from langfuse import get_client

        client = get_client()
        meta = {
            "phase": phase,
            "agent_id": agent_id,
            "session_id": session_id,
            "round": round,
            "execution": execution,
        }
        with client.start_as_current_observation(
            as_type="tool",
            name=name,
            input=inputs,
            metadata=meta,
        ) as obs:
            def _set_output(payload):
                try:
                    obs.update(output=payload)
                except Exception:  # noqa: BLE001
                    logger.warning("langfuse bridge set_output failed", exc_info=True)

            yield {"set_output": _set_output}
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Langfuse bridge_call failed; continuing without span: %s", exc
        )
        yield noop



def flush() -> None:
    if not enabled():
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse flush failed: %s", exc)


def flush_async() -> None:
    """Fire-and-forget flush; call only at turn/summary end, not mid-callbacks."""
    if not enabled():
        return

    def _run() -> None:
        try:
            from langfuse import get_client

            get_client().flush()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse async flush failed: %s", exc)

    threading.Thread(target=_run, name="langfuse-flush", daemon=True).start()


