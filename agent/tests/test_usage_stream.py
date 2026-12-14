"""Usage parsing + meter accumulation + turn/API wiring."""

from __future__ import annotations

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from harness.enums import StreamEventType
from harness.session import HarnessSession
from harness.turn import TurnService
from harness.usage import (
    TurnUsageMeter,
    UsageSnapshot,
    bind_turn_usage,
    estimate_message_tokens,
    parse_usage_from_message,
    record_and_emit_usage,
    reset_turn_usage,
)
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
    NullLtmRepository,
)


def _session() -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=NullLtmRepository(),
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )


def test_parse_usage_from_usage_metadata_dict():
    msg = SimpleNamespace(
        usage_metadata={"input_tokens": 100, "output_tokens": 20},
        response_metadata={},
    )
    assert parse_usage_from_message(msg) == (100, 20)


def test_parse_usage_from_usage_metadata_object():
    meta = SimpleNamespace(input_tokens=11, output_tokens=3)
    msg = SimpleNamespace(usage_metadata=meta, response_metadata={})
    assert parse_usage_from_message(msg) == (11, 3)


def test_parse_usage_from_alt_keys_in_usage_metadata():
    msg = SimpleNamespace(
        usage_metadata={"prompt_tokens": 9, "completion_tokens": 2},
        response_metadata={},
    )
    assert parse_usage_from_message(msg) == (9, 2)


def test_parse_usage_from_response_metadata():
    msg = SimpleNamespace(
        usage_metadata=None,
        response_metadata={
            "token_usage": {"prompt_tokens": 50, "completion_tokens": 7}
        },
    )
    assert parse_usage_from_message(msg) == (50, 7)


def test_snapshot_fill_zero_budget():
    assert UsageSnapshot(context_used=100, context_budget=0).fill == 0.0
    assert UsageSnapshot(context_used=8900, context_budget=8900).fill == 1.0


def test_meter_accumulates_and_fill():
    events: list[dict] = []
    from harness.runtime import usage_emitter

    token = usage_emitter.set(lambda p: events.append(p))
    meter_tok = bind_turn_usage(TurnUsageMeter())
    try:
        record_and_emit_usage(context_used=4450, context_budget=8900)
        record_and_emit_usage(input_tokens=100, output_tokens=25)
        record_and_emit_usage(input_tokens=40, output_tokens=10)
        assert events[-1]["input_tokens"] == 140
        assert events[-1]["output_tokens"] == 35
        assert events[-1]["total_tokens"] == 175
        assert events[-1]["context_budget"] == 8900
        assert abs(events[-1]["fill"] - 0.5) < 0.01
    finally:
        reset_turn_usage(meter_tok)
        usage_emitter.reset(token)


def test_estimate_message_tokens():
    msg = SimpleNamespace(content="hello world", tool_calls=None)
    assert estimate_message_tokens([msg]) > 0


def test_stream_event_type_usage():
    assert StreamEventType.USAGE == "usage"


def test_turn_handle_applies_usage_and_emits():
    hs = _session()
    hs.create_session(session_id="usage-turn", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    original = graph.run

    def run_with_usage(*args, **kwargs):
        record_and_emit_usage(
            input_tokens=12,
            output_tokens=4,
            context_used=1000,
            context_budget=8900,
        )
        return original(*args, **kwargs)

    graph.run = run_with_usage  # type: ignore[method-assign]
    ts = TurnService(session=hs, graph=graph)
    events: list[dict] = []
    result = ts.handle(
        "hello",
        session_id="usage-turn",
        user_id="u",
        on_usage=events.append,
    )
    assert result.reply
    assert result.input_tokens == 12
    assert result.output_tokens == 4
    assert result.total_tokens == 16
    assert result.context_used == 1000
    assert result.context_budget == 8900
    assert abs(result.fill - (1000 / 8900)) < 0.01
    assert events
    assert events[-1]["input_tokens"] == 12
    assert events[-1]["total_tokens"] == 16


def test_api_turn_and_stream_include_usage(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = _session()
    hs.create_session(session_id="usage-api", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    original = graph.run

    def run_with_usage(*args, **kwargs):
        record_and_emit_usage(
            input_tokens=8,
            output_tokens=2,
            context_used=4450,
            context_budget=8900,
        )
        return original(*args, **kwargs)

    graph.run = run_with_usage  # type: ignore[method-assign]
    ts = TurnService(session=hs, graph=graph)
    # turn/stream call handle_turn → harness.turn.get_turn_service (not api.main)
    monkeypatch.setattr(turn_mod, "_service", ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "handle_turn", turn_mod.handle_turn)

    client = TestClient(api_main.app)
    turn = client.post(
        "/v1/turn",
        json={
            "text": "hi",
            "session_id": "usage-api",
            "user_id": "u",
            "speak": False,
        },
    )
    assert turn.status_code == 200, turn.text
    body = turn.json()
    assert body["input_tokens"] == 8
    assert body["output_tokens"] == 2
    assert body["total_tokens"] == 10
    assert body["context_used"] == 4450
    assert body["context_budget"] == 8900
    assert abs(body["fill"] - 0.5) < 0.01

    stream = client.post(
        "/v1/turn/stream",
        json={
            "text": "again",
            "session_id": "usage-api",
            "user_id": "u",
            "speak": False,
        },
    )
    assert stream.status_code == 200, stream.text
    events = [json.loads(ln) for ln in stream.text.splitlines() if ln.strip()]
    usage_events = [e for e in events if e.get("type") == StreamEventType.USAGE]
    finals = [e for e in events if e.get("type") == StreamEventType.FINAL]
    assert usage_events, events
    assert usage_events[-1]["input_tokens"] == 8
    assert usage_events[-1]["output_tokens"] == 2
    assert finals
    assert finals[-1]["total_tokens"] == 10


def test_parse_cost_from_gateway_usage():
    from harness.usage import parse_cost_from_message

    msg = SimpleNamespace(
        usage_metadata=None,
        response_metadata={
            "token_usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "cost": 0.00021,
                "cost_details": {"upstream_inference_cost": 0.0002},
            }
        },
    )
    cost, entry = parse_cost_from_message(msg)
    assert abs(cost - 0.00021) < 1e-9
    assert entry is not None
    assert entry["cost"] == 0.00021


def test_final_includes_turn_id_and_cost(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod
    from harness.usage import record_and_emit_usage

    hs = _session()
    hs.create_session(session_id="usage-final-meta", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    original = graph.run

    def run_with_usage(*args, **kwargs):
        record_and_emit_usage(
            input_tokens=3,
            output_tokens=1,
            context_used=100,
            context_budget=1000,
            cost=0.0015,
            cost_entry={"cost": 0.0015, "prompt_tokens": 3, "completion_tokens": 1},
        )
        return original(*args, **kwargs)

    graph.run = run_with_usage  # type: ignore[method-assign]
    ts = TurnService(session=hs, graph=graph)
    monkeypatch.setattr(turn_mod, "_service", ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "handle_turn", turn_mod.handle_turn)

    client = TestClient(api_main.app)
    turn = client.post(
        "/v1/turn",
        json={
            "text": "hi",
            "session_id": "usage-final-meta",
            "user_id": "u",
            "speak": False,
        },
    )
    assert turn.status_code == 200, turn.text
    body = turn.json()
    assert body.get("turn_id"), body
    assert abs(float(body.get("cost") or 0) - 0.0015) < 1e-9
    assert body.get("cost_breakdown")
    assert body["context_used"] == 100
    assert body["context_budget"] == 1000
    # History already persisted synchronously with that assistant turn_id.
    got = hs.history.get_by_id("usage-final-meta", body["turn_id"])
    assert got is not None
    assert got.role == "assistant"

    stream = client.post(
        "/v1/turn/stream",
        json={
            "text": "again",
            "session_id": "usage-final-meta",
            "user_id": "u",
            "speak": False,
        },
    )
    assert stream.status_code == 200, stream.text
    events = [json.loads(ln) for ln in stream.text.splitlines() if ln.strip()]
    finals = [e for e in events if e.get("type") == StreamEventType.FINAL]
    assert finals
    final = finals[-1]
    assert final.get("turn_id"), final
    assert abs(float(final.get("cost") or 0) - 0.0015) < 1e-9
    assert final.get("cost_breakdown")
    assert final["context_used"] == 100



def test_stream_usage_metadata_plus_response_cost():
    """Stream chunks often split tokens (usage_metadata) from gateway cost (response_metadata)."""
    from harness.usage import parse_cost_from_message

    msg = SimpleNamespace(
        usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
        response_metadata={
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "total_tokens": 15,
                "cost": 0.0015,
                "cost_details": {"total_cost": 0.0015},
            },
            "cost": 0.0015,
        },
    )
    cost, blob = parse_cost_from_message(msg)
    assert abs(cost - 0.0015) < 1e-9
    assert blob and blob.get("cost") == 0.0015


def test_cost_shapes_do_not_break():
    """Weird / missing provider cost shapes must not raise or poison metering."""
    from harness.usage import parse_cost_from_message, record_and_emit_usage, bind_turn_usage, reset_turn_usage

    # No cost (typical OpenAI) → ignored for cost_breakdown
    openaiish = SimpleNamespace(
        usage_metadata={"input_tokens": 5, "output_tokens": 2},
        response_metadata={},
    )
    assert parse_cost_from_message(openaiish) == (0.0, None)

    # Nested cost_details (OpenRouter-ish)
    nested = SimpleNamespace(
        usage_metadata=None,
        response_metadata={
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "cost_details": {"total_cost": "0.0003"},
            }
        },
    )
    cost, entry = parse_cost_from_message(nested)
    assert abs(cost - 0.0003) < 1e-9
    assert isinstance(entry, dict)

    # Dict cost object
    dict_cost = SimpleNamespace(
        usage_metadata=None,
        response_metadata={"token_usage": {"cost": {"amount": 0.01, "currency": "USD"}}},
    )
    cost, entry = parse_cost_from_message(dict_cost)
    assert abs(cost - 0.01) < 1e-9
    assert entry is not None

    # Garbage cost must not raise and must not invent a numeric cost
    garbage = SimpleNamespace(
        usage_metadata=None,
        response_metadata={"usage": {"cost": object(), "prompt_tokens": 3}},
    )
    cost, entry = parse_cost_from_message(garbage)
    assert cost == 0.0
    assert entry is not None  # cost key present → breakdown kept, JSON-safe

    # Metering path stays alive with bad cost_entry type
    from harness.runtime import usage_emitter

    events: list[dict] = []
    token = usage_emitter.set(lambda p: events.append(p))
    meter_tok = bind_turn_usage(TurnUsageMeter())
    try:
        snap = record_and_emit_usage(
            input_tokens=4,
            output_tokens=1,
            cost="nope",
            cost_entry=["not", "a", "dict"],  # type: ignore[arg-type]
        )
        assert snap is not None
        assert snap.input_tokens == 4
        assert snap.output_tokens == 1
        assert snap.cost == 0.0
        assert snap.cost_breakdown == []
    finally:
        reset_turn_usage(meter_tok)
        usage_emitter.reset(token)
