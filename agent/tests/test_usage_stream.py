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
