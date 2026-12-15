"""Bridge hook spans must appear under the turn trace (facade, not backend leak)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_E2E = Path(__file__).resolve().parent / "e2e"
if str(_E2E) not in sys.path:
    sys.path.insert(0, str(_E2E))

from harness.bridge import BridgeBinding, BridgesConfig  # noqa: E402
from harness.graph import SupportAgentGraph  # noqa: E402
from harness.hooks import BeforeTurnPatch  # noqa: E402
from harness.observability import observe_bridge, observe_turn  # noqa: E402
from harness.session import HarnessSession  # noqa: E402
from harness.turn import TurnService  # noqa: E402
from harness.turn_scope import bind_turn_scope, make_turn_scope  # noqa: E402
from support.fake_bridge import FakeAgentBridgeClient  # noqa: E402
from tests.fake_graph import FakeSupportAgentGraph  # noqa: E402
from tests.fakes import (  # noqa: E402
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionMemory,
)

# Canvas used for both pre_turn and post_draft in live debugging.
CANVAS_ID = "efab4c1af87b11f1a2223bf83dc6677f"
LOG_PATH = Path("/tmp/bridge_observe_spans.log")


def _bridges_both() -> BridgesConfig:
    binding = BridgeBinding(
        enabled=True,
        canvas_id=CANVAS_ID,
        execution="jit",
        max_feedback_calls=1,
        on_reject="continue",
    )
    return BridgesConfig(pre_turn=binding, post_draft=binding)


@pytest.fixture
def bridge_log():
    LOG_PATH.write_text("")
    logger = logging.getLogger("harness.observability")
    handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(levelname)s %(name)s %(message)s")
    )
    prev = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    # Phoenix backend logger too (span creation).
    ph = logging.getLogger("harness.observability.phoenix_backend")
    ph.setLevel(logging.INFO)
    ph.addHandler(handler)
    try:
        yield LOG_PATH
    finally:
        logger.removeHandler(handler)
        ph.removeHandler(handler)
        logger.setLevel(prev)
        handler.close()


@pytest.fixture
def phoenix_memory_spans(monkeypatch):
    """Wire Phoenix backend to an in-memory OTEL exporter (no collector)."""
    import harness.observability.phoenix_backend as pb

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("supersupport.phoenix.test")

    monkeypatch.setenv("TRACING_BACKEND", "phoenix")
    monkeypatch.setenv("PHOENIX_API_KEY", "test-key-for-spans")
    monkeypatch.setattr(pb, "enabled", lambda: True)
    monkeypatch.setattr(pb, "ensure", lambda: True)
    monkeypatch.setattr(pb, "_tracer", tracer)
    monkeypatch.setattr(pb, "_provider", provider)
    monkeypatch.setattr(pb, "_instrumented", True)
    return exporter


def test_observability_not_leaked_into_turn_graph():
    """Business logic talks to the facade only — no phoenix/langfuse imports."""
    turn_src = Path(__file__).resolve().parents[1] / "harness" / "turn.py"
    graph_src = Path(__file__).resolve().parents[1] / "harness" / "graph.py"
    for src in (turn_src, graph_src):
        text = src.read_text(encoding="utf-8")
        assert "phoenix_backend" not in text
        assert "langfuse_backend" not in text
        assert "observe_bridge" in text
        assert "from harness.observability import" in text


def test_pre_and_post_bridge_spans_under_turn(
    monkeypatch, phoenix_memory_spans, bridge_log
):
    """pre_turn + post_draft each open bridge.* child spans; log file proves it."""
    fake = FakeAgentBridgeClient()
    fake.script_final(
        {
            "approved": True,
            "feedback": "hook-note-from-canvas",
            "persist_history": False,
        }
    )

    import harness.turn as turn_mod
    import harness.graph as graph_mod

    monkeypatch.setattr(turn_mod, "get_agent_bridge", lambda: fake)
    monkeypatch.setattr(
        "harness.clients.get_agent_bridge", lambda: fake
    )

    from tests.fakes import InMemorySessionConfigRepository

    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )

    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    bridges = _bridges_both()
    sid = "bridge-span-sess"

    class _FakeFactory:
        def create(self, **kwargs):
            return MagicMock()

    real_graph = SupportAgentGraph(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        llm_factory=_FakeFactory(),
    )

    scope = make_turn_scope(
        session_id=sid,
        hooks_enabled=True,
        bridges=bridges,
    )

    with observe_turn(
        session_id=sid,
        user_text="hello hooks",
        user_id="u1",
        tags=["harness", "turn", "bridge-test"],
    ):
        with bind_turn_scope(scope):
            patch, abort = ts._run_pre_turn_bridge(
                scope=scope,
                user_text="hello hooks",
                patch=BeforeTurnPatch(),
            )
            assert abort is None
            assert any(
                "hook-note-from-canvas" in (m.content or "")
                for m in (patch.messages or [])
            )

            # Reset script for post_draft call.
            fake.script_final(
                {
                    "approved": True,
                    "feedback": "post-draft-ok",
                    "persist_history": False,
                }
            )
            out = real_graph._bridge_node(
                {
                    "session_id": sid,
                    "user_text": "hello hooks",
                    "reply": "draft reply",
                    "messages": [AIMessage(content="draft reply")],
                    "bridge_round": 1,
                }
            )
            assert out.get("bridge_continue") is False

    spans = phoenix_memory_spans.get_finished_spans()
    names = [s.name for s in spans]
    assert "supersupport-turn" in names
    assert "bridge.pre_turn" in names
    assert "bridge.post_draft" in names

    # Bridge span outputs must carry the canvas final (approved/feedback).
    from openinference.semconv.trace import SpanAttributes

    attrs_by_name = {s.name: s for s in spans}
    for child_name in ("bridge.pre_turn", "bridge.post_draft"):
        out_raw = attrs_by_name[child_name].attributes.get(SpanAttributes.OUTPUT_VALUE)
        assert out_raw, f"{child_name} missing OUTPUT_VALUE"
        assert "approved" in str(out_raw)

    # Child relationship: bridge spans parented under the turn span.
    by_name = {s.name: s for s in spans}
    turn_span = by_name["supersupport-turn"]
    for child_name in ("bridge.pre_turn", "bridge.post_draft"):
        child = by_name[child_name]
        assert child.parent is not None
        assert child.parent.span_id == turn_span.context.span_id

    # Canvas id reached the fake client for both phases.
    phases = [c["input"]["phase"] for c in fake.calls]
    assert phases == ["pre_turn", "post_draft"]
    assert all(c["agent_id"] == CANVAS_ID for c in fake.calls)

    log_text = bridge_log.read_text(encoding="utf-8")
    assert "bridge.span enter phase=pre_turn" in log_text
    assert "bridge.span enter phase=post_draft" in log_text
    assert "bridge.span exit phase=pre_turn" in log_text
    assert "bridge.span output phase=pre_turn" in log_text
    assert "hook-note-from-canvas" in log_text
    assert "bridge.span output phase=post_draft" in log_text
    assert "post-draft-ok" in log_text
    assert "bridge.span exit phase=post_draft" in log_text
    assert f"agent_id={CANVAS_ID}" in log_text
    assert "phoenix bridge_call span=bridge.pre_turn" in log_text
    assert "phoenix bridge_call span=bridge.post_draft" in log_text


def test_observe_bridge_logs_even_when_tracing_off(monkeypatch, bridge_log):
    monkeypatch.setenv("TRACING_BACKEND", "off")
    with observe_bridge(
        phase="pre_turn",
        agent_id=CANVAS_ID,
        session_id="s",
        round=1,
        execution="jit",
    ) as rec:
        rec["set_output"]({"approved": True, "feedback": "offline-note"})
    log_text = bridge_log.read_text(encoding="utf-8")
    assert "bridge.span enter phase=pre_turn" in log_text
    assert "bridge.span skip phase=pre_turn" in log_text
    assert "bridge.span output phase=pre_turn" in log_text
    assert "offline-note" in log_text
    assert "bridge.span exit phase=pre_turn" in log_text
