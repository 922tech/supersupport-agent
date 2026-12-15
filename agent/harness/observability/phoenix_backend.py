"""Phoenix backend via arize-phoenix-otel (phoenix.otel) + OpenInference."""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_provider = None
_tracer = None
_instrumented = False


def enabled() -> bool:
    flag = (os.getenv("PHOENIX_ENABLED") or "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if (os.getenv("PHOENIX_API_KEY") or "").strip():
        return True
    return flag in ("1", "true", "yes", "on")


def _otlp_http_endpoint() -> str:
    """Full OTLP HTTP traces URL.

    phoenix.otel only auto-appends ``/v1/traces`` when endpoint is omitted.
    An explicit bare origin (``http://host:6006``) is forwarded as-is and
    POSTs to ``/`` → 405. Always give the signal path for http/protobuf.
    """
    raw = (
        os.getenv("PHOENIX_COLLECTOR_ENDPOINT")
        or os.getenv("PHOENIX_OTLP_ENDPOINT")
        or "http://localhost:6006"
    ).strip().rstrip("/")
    parsed = urlparse(raw)
    path = (parsed.path or "").rstrip("/")
    if path.endswith("/v1/traces"):
        return urlunparse((parsed.scheme, parsed.netloc, "/v1/traces", "", "", ""))
    base_path = path if path not in ("", "/") else ""
    return urlunparse(
        (parsed.scheme, parsed.netloc, f"{base_path}/v1/traces", "", "", "")
    )


def _project_name() -> str:
    return (os.getenv("PHOENIX_PROJECT_NAME") or "supersupport").strip() or "supersupport"


def ensure() -> bool:
    global _provider, _tracer, _instrumented
    if not enabled():
        return False
    if _instrumented and _provider is not None:
        return True
    with _lock:
        if _instrumented and _provider is not None:
            return True
        try:
            from openinference.instrumentation.langchain import LangChainInstrumentor
            from phoenix.otel import register
        except Exception as exc:  # noqa: BLE001
            logger.warning("Phoenix deps unavailable: %s", exc)
            return False

        api_key = (os.getenv("PHOENIX_API_KEY") or "").strip() or None
        endpoint = _otlp_http_endpoint()
        try:
            # Dedicated provider — do not replace any global/Langfuse provider.
            # protocol=http/protobuf: local Phoenix serves OTLP HTTP on :6006
            # (bare origin would otherwise default to gRPC).
            provider = register(
                endpoint=endpoint,
                project_name=_project_name(),
                batch=True,
                protocol="http/protobuf",
                set_global_tracer_provider=False,
                auto_instrument=False,
                verbose=False,
                api_key=api_key,
            )
            LangChainInstrumentor().instrument(tracer_provider=provider)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Phoenix register/instrument failed: %s", exc)
            return False

        _provider = provider
        _tracer = provider.get_tracer("supersupport.phoenix")
        _instrumented = True
        logger.info(
            "Phoenix tracing enabled endpoint=%s project=%s",
            endpoint,
            _project_name(),
        )
        return True


def _get_tracer():
    if not ensure():
        return None
    return _tracer


@contextmanager
def turn(
    *,
    session_id: str,
    user_text: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
    name: str = "supersupport-turn",
    turn_config: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """OpenInference session attrs + agent root span. Callbacks come from instrumentor."""
    tracer = _get_tracer()
    if tracer is None:
        yield {}
        return

    try:
        from openinference.instrumentation import using_attributes
        from openinference.semconv.trace import (
            OpenInferenceSpanKindValues,
            SpanAttributes,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Phoenix imports failed: %s", exc)
        yield {}
        return

    tag_list = list(tags or ["harness", "turn"])
    turn_cfg = dict(turn_config or {})
    # Nested object in metadata JSON (what Phoenix shows on LangGraph child spans).
    meta: dict[str, Any] = {
        "session_id": session_id,
        "user_text_preview": (user_text or "")[:500],
        "turn_config": turn_cfg,
    }
    with using_attributes(
        session_id=session_id or "",
        user_id=user_id or "",
        metadata=meta,
        tags=tag_list,
    ):
        with tracer.start_as_current_span(name) as span:
            span.set_attribute(
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.AGENT.value,
            )
            span.set_attribute(SpanAttributes.SESSION_ID, session_id or "")
            if user_id:
                span.set_attribute(SpanAttributes.USER_ID, user_id)
            input_payload = {
                "user_text": user_text,
                "session_id": session_id,
                "turn_config": turn_cfg,
            }
            span.set_attribute(
                SpanAttributes.INPUT_VALUE,
                json.dumps(input_payload, default=str)[:20_000],
            )
            # Root span often lacks LC metadata merge — set METADATA explicitly.
            span.set_attribute(
                SpanAttributes.METADATA,
                json.dumps(meta, default=str)[:20_000],
            )
            try:
                yield {
                    "metadata": {
                        "phoenix_session_id": session_id,
                        "phoenix_user_id": user_id or "",
                        "phoenix_tags": tag_list,
                        # Flows onto LangGraph node spans via run.extra.metadata.
                        "turn_config": turn_cfg,
                    },
                    "run_name": "supersupport-react",
                }
            except Exception as exc:
                span.set_attribute(
                    SpanAttributes.OUTPUT_VALUE,
                    json.dumps({"error": str(exc)}, default=str)[:8_000],
                )
                span.record_exception(exc)
                raise
            finally:
                flush_async()


@contextmanager
def context_summary(
    *,
    session_id: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    with turn(
        session_id=session_id,
        user_text="",
        user_id=user_id,
        tags=tags or ["harness", "context", "compression"],
        name="supersupport-context-summary",
    ) as cfg:
        if cfg:
            cfg = dict(cfg)
            cfg["run_name"] = "context-summary"
            meta = dict(cfg.get("metadata") or {})
            meta["phase"] = "context_summary"
            cfg["metadata"] = meta
        yield cfg


def record_context(ctx: dict[str, Any]) -> None:
    tracer = _get_tracer()
    if tracer is None or not ctx:
        return
    try:
        from openinference.semconv.trace import (
            OpenInferenceSpanKindValues,
            SpanAttributes,
        )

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
        with tracer.start_as_current_span("context") as span:
            span.set_attribute(
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.CHAIN.value,
            )
            span.set_attribute(
                SpanAttributes.INPUT_VALUE, json.dumps(payload, default=str)[:20_000]
            )
            span.set_attribute(
                SpanAttributes.OUTPUT_VALUE,
                json.dumps(
                    {
                        "has_user_md": bool((ctx.get("user_md") or "").strip()),
                        "has_agent_md": bool((ctx.get("agent_md") or "").strip()),
                        "has_ltm": bool((ctx.get("ltm") or "").strip()),
                        "was_compressed": bool(ctx.get("was_compressed")),
                    },
                    default=str,
                ),
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Phoenix record_context failed: %s", exc)


def set_output(*, reply: str) -> None:
    if _tracer is None and not ensure():
        return
    try:
        from openinference.semconv.trace import SpanAttributes
        from opentelemetry import trace

        span = trace.get_current_span()
        if span is None or not span.is_recording():
            return
        span.set_attribute(
            SpanAttributes.OUTPUT_VALUE,
            json.dumps({"reply": reply}, default=str)[:20_000],
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Phoenix set_output failed: %s", exc)


def flush() -> None:
    if _provider is None:
        return
    try:
        _provider.force_flush()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Phoenix flush failed: %s", exc)



@contextmanager
def bridge_call(
    *,
    phase: str,
    agent_id: str = "",
    session_id: str = "",
    round: int = 1,
    execution: str = "jit",
    inputs: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Child span for an external bridge/hook call (AZM), under the current turn.

    Yields a small recorder: call ``recorder["set_output"](payload)`` so Phoenix
    gets ``OUTPUT_VALUE`` (bridge finals / feedback).
    """
    tracer = _get_tracer()
    if tracer is None:
        yield {"set_output": lambda _payload: None}
        return
    try:
        from openinference.semconv.trace import (
            OpenInferenceSpanKindValues,
            SpanAttributes,
        )
    except Exception:  # noqa: BLE001
        yield {"set_output": lambda _payload: None}
        return

    name = f"bridge.{phase or 'call'}"
    logger.info(
        "phoenix bridge_call span=%s agent_id=%s session_id=%s",
        name,
        agent_id,
        session_id,
    )
    with tracer.start_as_current_span(name) as span:
        try:
            span.set_attribute(
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.TOOL.value,
            )
        except Exception:  # noqa: BLE001
            pass
        meta = {
            "phase": phase,
            "agent_id": agent_id,
            "session_id": session_id,
            "round": round,
            "execution": execution,
        }
        span.set_attribute(
            SpanAttributes.METADATA,
            json.dumps(meta, default=str)[:8_000],
        )
        if inputs is not None:
            span.set_attribute(
                SpanAttributes.INPUT_VALUE,
                json.dumps(inputs, default=str, ensure_ascii=False)[:12_000],
            )

        def _set_output(payload: Any) -> None:
            try:
                span.set_attribute(
                    SpanAttributes.OUTPUT_VALUE,
                    json.dumps(payload, default=str, ensure_ascii=False)[:12_000],
                )
            except Exception:  # noqa: BLE001
                logger.warning("phoenix bridge set_output failed", exc_info=True)

        try:
            yield {"set_output": _set_output}
        except Exception as exc:
            span.record_exception(exc)
            raise


def flush_async() -> None:
    if _provider is None:
        return
    threading.Thread(target=flush, name="phoenix-flush", daemon=True).start()
