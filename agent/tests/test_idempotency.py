"""Session + turn idempotency."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from harness.idempotency import (
    IdempotencyConflictError,
    TurnIdempotencyClaim,
    TurnInProgressError,
    request_hash,
    turn_claim_id,
)
from harness.session import HarnessSession
from harness.turn import TurnService
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemoryResumeClaimRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)


def _hs() -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
        resume_claims=InMemoryResumeClaimRepository(),
    )


def test_session_create_retry_returns_existing(monkeypatch):
    from api import main as api_main

    hs = _hs()
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)

    payload = {
        "session_id": "sess-idem",
        "system_prompt": "You are A.",
        "mcp_servers": {},
    }
    r1 = client.post("/v1/sessions", json=payload)
    assert r1.status_code == 200, r1.text
    r2 = client.post(
        "/v1/sessions",
        json={**payload, "system_prompt": "You are B."},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["session_id"] == "sess-idem"
    cfg = hs.get_session_config("sess-idem")
    assert cfg is not None
    assert cfg.system_prompt == "You are A."


def test_turn_idempotent_replay_same_key():
    hs = _hs()
    hs.create_session(session_id="s1", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    svc = TurnService(session=hs, graph=graph)

    a = svc.handle("hello", "s1", idempotency_key="k1")
    assert a.reply
    assert graph.run_calls == 1

    b = svc.handle("hello", "s1", idempotency_key="k1")
    assert b.reply == a.reply
    assert graph.run_calls == 1


def test_turn_idempotent_conflict_different_body():
    hs = _hs()
    hs.create_session(session_id="s2", system_prompt="hi")
    svc = TurnService(session=hs, graph=FakeSupportAgentGraph())
    svc.handle("hello", "s2", idempotency_key="k2")
    with pytest.raises(IdempotencyConflictError):
        svc.handle("goodbye", "s2", idempotency_key="k2")


def test_turn_in_progress_raises():
    hs = _hs()
    hs.create_session(session_id="s3", system_prompt="hi")
    h = request_hash(
        text="hello",
        attachments=[],
        mcp_tools=None,
        bridges=None,
        hooks_enabled=None,
        max_llm_calls=None,
        approval_mode=None,
        locale=None,
        interrupted=False,
        user_id="",
    )
    claim = TurnIdempotencyClaim.begin(session_id="s3", key="k3", request_hash=h)
    assert hs.try_begin_turn_claim(claim)

    svc = TurnService(session=hs, graph=FakeSupportAgentGraph())
    with pytest.raises(TurnInProgressError):
        svc.handle("hello", "s3", idempotency_key="k3")


def test_turn_in_progress_409_via_api(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = _hs()
    hs.create_session(session_id="s3", system_prompt="hi")
    h = request_hash(
        text="hello",
        attachments=[],
        mcp_tools={},
        bridges=None,
        hooks_enabled=None,
        max_llm_calls=None,
        approval_mode=None,
        locale=None,
        interrupted=False,
        user_id="",
    )
    claim = TurnIdempotencyClaim.begin(session_id="s3", key="k3", request_hash=h)
    assert hs.try_begin_turn_claim(claim)

    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/turn",
        json={"text": "hello", "session_id": "s3", "mcp_tools": {}},
        headers={"Idempotency-Key": "k3"},
    )
    assert r.status_code == 409, r.text
    assert r.json()["detail"]["code"] == "turn_in_progress"


def test_claim_id_stable():
    assert turn_claim_id("s", "k") == "turn:s:k"


def test_turn_without_key_not_deduped():
    hs = _hs()
    hs.create_session(session_id="s-nokey", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    svc = TurnService(session=hs, graph=graph)
    svc.handle("hello", "s-nokey")
    svc.handle("hello", "s-nokey")
    assert graph.run_calls == 2


def test_header_idempotency_key_replays(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = _hs()
    hs.create_session(session_id="s-hdr", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    ts = TurnService(session=hs, graph=graph)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)

    r1 = client.post(
        "/v1/turn",
        json={"text": "hello", "session_id": "s-hdr", "mcp_tools": {}},
        headers={"Idempotency-Key": "header-key"},
    )
    assert r1.status_code == 200, r1.text
    assert graph.run_calls == 1

    r2 = client.post(
        "/v1/turn",
        json={"text": "hello", "session_id": "s-hdr", "mcp_tools": {}},
        headers={"Idempotency-Key": "header-key"},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["reply"] == r1.json()["reply"]
    assert graph.run_calls == 1


def test_same_key_different_sessions_independent():
    hs = _hs()
    hs.create_session(session_id="sa", system_prompt="hi")
    hs.create_session(session_id="sb", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    svc = TurnService(session=hs, graph=graph)
    svc.handle("hello", "sa", idempotency_key="shared")
    svc.handle("hello", "sb", idempotency_key="shared")
    assert graph.run_calls == 2


def test_expired_in_flight_allows_rerun():
    hs = _hs()
    hs.create_session(session_id="s-exp", system_prompt="hi")
    h = request_hash(
        text="hello",
        attachments=[],
        mcp_tools=None,
        bridges=None,
        hooks_enabled=None,
        max_llm_calls=None,
        approval_mode=None,
        locale=None,
        interrupted=False,
        user_id="",
    )
    claim = TurnIdempotencyClaim.begin(
        session_id="s-exp", key="k-exp", request_hash=h
    )
    claim.created_at = (
        datetime.now(timezone.utc) - timedelta(seconds=10_000)
    ).isoformat().replace("+00:00", "Z")
    assert hs.try_begin_turn_claim(claim)

    graph = FakeSupportAgentGraph()
    svc = TurnService(session=hs, graph=graph)
    result = svc.handle("hello", "s-exp", idempotency_key="k-exp")
    assert result.reply
    assert graph.run_calls == 1


def test_idempotency_key_too_long_400(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = _hs()
    hs.create_session(session_id="s-long", system_prompt="hi")
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/turn",
        json={"text": "hello", "session_id": "s-long", "mcp_tools": {}},
        headers={"Idempotency-Key": "x" * 300},
    )
    assert r.status_code == 400, r.text


def test_whitespace_key_treated_as_absent():
    hs = _hs()
    hs.create_session(session_id="s-ws", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    svc = TurnService(session=hs, graph=graph)
    svc.handle("hello", "s-ws", idempotency_key="   ")
    svc.handle("hello", "s-ws", idempotency_key="\t")
    assert graph.run_calls == 2


def test_api_conflict_409(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = _hs()
    hs.create_session(session_id="s-conf", system_prompt="hi")
    graph = FakeSupportAgentGraph()
    ts = TurnService(session=hs, graph=graph)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r1 = client.post(
        "/v1/turn",
        json={"text": "hello", "session_id": "s-conf", "mcp_tools": {}},
        headers={"Idempotency-Key": "k-conf"},
    )
    assert r1.status_code == 200, r1.text
    r2 = client.post(
        "/v1/turn",
        json={"text": "different", "session_id": "s-conf", "mcp_tools": {}},
        headers={"Idempotency-Key": "k-conf"},
    )
    assert r2.status_code == 409, r2.text
    assert r2.json()["detail"]["code"] == "idempotency_conflict"
    assert graph.run_calls == 1
