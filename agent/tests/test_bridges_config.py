"""BridgesConfig session persistence + resolve overlay (backward compatible)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from harness.bridge import (
    BRIDGE_N_LAST_TURNS_MAX,
    BridgeBinding,
    BridgesConfig,
    overlay_bridges,
    resolve_bridges,
)
from harness.session import HarnessSession, SessionConfig
from harness.turn import TurnService
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)


def test_missing_bridges_key_is_inactive():
    cfg = SessionConfig.from_dict(
        {"session_id": "s1", "system_prompt": "hi", "mcp_servers": {}}
    )
    assert cfg.bridges.any_active() is False
    assert cfg.bridges.pre_turn.enabled is False
    assert cfg.bridges.post_draft.enabled is False


def test_session_bridges_roundtrip():
    bridges = BridgesConfig(
        post_draft=BridgeBinding(
            enabled=True,
            canvas_id="rubric-gate",
            max_feedback_calls=3,
            context={"n_last_turns": 4, "include": ["user", "assistant"]},
        )
    )
    cfg = SessionConfig(session_id="s2", system_prompt="hi", bridges=bridges)
    got = SessionConfig.from_dict(cfg.to_dict())
    assert got.bridges.post_draft.is_active() is True
    assert got.bridges.post_draft.canvas_id == "rubric-gate"
    assert got.bridges.post_draft.max_feedback_calls == 3
    assert got.bridges.pre_turn.is_active() is False


def test_enabled_without_canvas_id_not_active():
    b = BridgeBinding(enabled=True, canvas_id="")
    assert b.is_active() is False


def test_resolve_profile_session_turn_replace():
    profile = {
        "pre_turn": {"enabled": True, "canvas_id": "prep", "on_reject": "continue"},
        "post_draft": {"enabled": True, "canvas_id": "gate", "max_feedback_calls": 2},
    }
    session = {"post_draft": {"max_feedback_calls": 5, "canvas_id": "gate-b"}}
    turn = {"post_draft": {"context": {"n_last_turns": 2, "include": ["user"]}}}
    eff = resolve_bridges(profile, session, turn)
    assert eff.pre_turn.canvas_id == "prep"
    assert eff.post_draft.canvas_id == "gate-b"
    assert eff.post_draft.max_feedback_calls == 5
    assert eff.post_draft.context.n_last_turns == 2
    assert eff.post_draft.context.include == ("user",)


def test_resolve_clamps_n_last_turns():
    eff = resolve_bridges(
        None,
        {"post_draft": {"enabled": True, "canvas_id": "x", "context": {"n_last_turns": 999}}},
        None,
    )
    assert eff.post_draft.context.n_last_turns == BRIDGE_N_LAST_TURNS_MAX


def test_overlay_context_replaces_entirely():
    base = BridgesConfig(
        post_draft=BridgeBinding(
            enabled=True,
            canvas_id="x",
            context={"n_last_turns": 6, "include": ["user", "assistant", "tool"]},
        )
    )
    got = overlay_bridges(
        base, {"post_draft": {"context": {"n_last_turns": 1, "include": ["user"]}}}
    )
    assert got.post_draft.context.include == ("user",)
    assert got.post_draft.context.n_last_turns == 1


def test_api_create_session_without_bridges_compat(monkeypatch):
    from api import main as api_main

    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are a bot.",
            "session_id": "bridge-compat",
            "mcp_servers": {},
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bridges"]["pre_turn"]["enabled"] is False
    assert body["bridges"]["post_draft"]["enabled"] is False
    got = client.get("/v1/sessions/bridge-compat")
    assert got.status_code == 200
    assert got.json()["bridges"]["post_draft"]["canvas_id"] == ""


def test_api_create_session_with_bridges(monkeypatch):
    from api import main as api_main

    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are a bot.",
            "session_id": "bridge-on",
            "mcp_servers": {},
            "bridges": {
                "post_draft": {
                    "enabled": True,
                    "canvas_id": "rubric-gate",
                    "max_feedback_calls": 3,
                }
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bridges"]["post_draft"]["enabled"] is True
    assert body["bridges"]["post_draft"]["canvas_id"] == "rubric-gate"
    assert body["bridges"]["post_draft"]["max_feedback_calls"] == 3


def test_bridge_binding_accepts_legacy_max_rounds():
    from harness.bridge import BridgeBinding

    got = BridgeBinding.model_validate(
        {"enabled": True, "canvas_id": "c", "max_rounds": 4}
    )
    assert got.max_feedback_calls == 4
