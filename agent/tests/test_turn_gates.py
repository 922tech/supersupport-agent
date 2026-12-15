"""Per-turn hooks_enabled / max_llm_calls and compile-time bridge graph pick."""

from __future__ import annotations

from fastapi.testclient import TestClient

from harness.bridge import BridgeBinding, BridgesConfig
from harness.session import HarnessSession, SessionConfig
from harness.turn import TurnService
from harness.turn_scope import make_turn_scope
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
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
    )


def test_session_defaults_hooks_and_max_llm_calls_roundtrip():
    cfg = SessionConfig(
        session_id="g1",
        system_prompt="hi",
        hooks_enabled=False,
        max_llm_calls=7,
    )
    got = SessionConfig.from_dict(cfg.to_dict())
    assert got.hooks_enabled is False
    assert got.max_llm_calls == 7


def test_missing_hooks_max_llm_calls_compat():
    got = SessionConfig.from_dict(
        {"session_id": "g2", "system_prompt": "hi", "mcp_servers": {}}
    )
    assert got.hooks_enabled is True
    assert got.max_llm_calls == 0


def test_api_turn_accepts_hooks_enabled_false(monkeypatch):
    from api import main as api_main

    hs = _hs()
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    hs.create_session(
        session_id="gate-sess",
        system_prompt="You are a bot.",
        mcp_servers={},
    )
    client = TestClient(api_main.app)
    # Fake graph turn — just ensure request validation allows hooks_enabled
    r = client.post(
        "/v1/turn",
        json={
            "text": "hello",
            "session_id": "gate-sess",
            "hooks_enabled": False,
            "max_llm_calls": 3,
            "mcp_tools": {},
        },
    )
    assert r.status_code == 200, r.text


def test_scope_carries_gates():
    scope = make_turn_scope(
        hooks_enabled=False,
        max_llm_calls=4,
        bridges=BridgesConfig(
            post_draft=BridgeBinding(enabled=True, canvas_id="gate")
        ),
    )
    assert scope.hooks_enabled is False
    assert scope.max_llm_calls == 4
    assert scope.bridges.post_draft.is_active() is True


def test_session_config_accepts_legacy_max_turns_key():
    from harness.session import SessionConfig

    got = SessionConfig.from_dict({"session_id": "s", "max_turns": 9})
    assert got.max_llm_calls == 9
