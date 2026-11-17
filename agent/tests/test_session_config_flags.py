"""Session config: max_messages + memory_enabled."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from harness.session import HarnessSession, SessionConfig
from harness.tools import get_agent_tools
from harness.turn import TurnService
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)
from tests.fake_graph import FakeSupportAgentGraph


def _session() -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )


def test_session_config_roundtrip_new_fields():
    cfg = SessionConfig(
        session_id="s1",
        system_prompt="hi",
        max_messages=40,
        memory_enabled=False,
    )
    got = SessionConfig.from_dict(cfg.to_dict())
    assert got.max_messages == 40
    assert got.memory_enabled is False


def test_api_create_and_get_session_flags(monkeypatch):
    from api import main as api_main

    hs = _session()
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)

    client = TestClient(api_main.app)
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are a bot.",
            "session_id": "flag-sess",
            "max_messages": 25,
            "memory_enabled": False,
            "mcp_servers": {},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["session_id"] == "flag-sess"
    assert body["max_messages"] == 25
    assert body["memory_enabled"] is False

    got = client.get("/v1/sessions/flag-sess")
    assert got.status_code == 200
    assert got.json()["max_messages"] == 25
    assert got.json()["memory_enabled"] is False


def test_api_rejects_max_messages_over_limit(monkeypatch):
    from api import main as api_main

    hs = _session()
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are a bot.",
            "max_messages": 101,
        },
    )
    assert r.status_code == 422


def test_turn_respects_session_max_messages():
    hs = _session()
    hs.create_session(
        session_id="cap",
        system_prompt="hi",
        max_messages=4,
        memory_enabled=True,
    )
    # Seed 4 visible messages → next turn fails.
    for i in range(4):
        role = "user" if i % 2 == 0 else "assistant"
        hs.history.append("cap", role, f"m{i}", user_id="u")

    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    with pytest.raises(ValueError, match="session history full"):
        ts.handle("hello", session_id="cap", user_id="u")


def test_get_agent_tools_omits_memory_when_disabled():
    names = {t.name for t in get_agent_tools(memory_enabled=False)}
    assert "memory_edit" not in names
    assert "list_mcp_tools" in names
    assert "memory_edit" in {t.name for t in get_agent_tools(memory_enabled=True)}

def test_commit_turn_skips_ltm_when_memory_disabled():
    class TrackingWorker:
        def __init__(self) -> None:
            self.jobs = []

        def start(self) -> None:
            return None

        def enqueue(self, job) -> None:
            self.jobs.append(job)

    hs = _session()
    worker = TrackingWorker()
    hs.ltm_worker = worker  # type: ignore[assignment]
    hs.create_session(
        session_id="nomem",
        system_prompt="hi",
        memory_enabled=False,
    )
    hs.commit_turn(
        "nomem",
        user_id="u",
        user_text="hi",
        assistant_text="hello",
    )
    assert worker.jobs == []

    hs.session_configs.create(
        session_id="yesmem2",
        system_prompt="hi",
        memory_enabled=True,
    )
    hs.commit_turn(
        "yesmem2",
        user_id="u",
        user_text="hi",
        assistant_text="hello",
    )
    assert len(worker.jobs) == 1
