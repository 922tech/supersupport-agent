"""Per-turn LLM override + plain MCP headers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from harness.cipher import encrypt_mcp_credentials
from harness.llm import TurnLlmConfig
from harness.session import HarnessSession
from harness.turn import TurnService
from harness.turn_scope import bind_turn_scope, make_turn_scope
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)


def test_turn_llm_config_requires_secret():
    with pytest.raises(ValidationError):
        TurnLlmConfig(model="m", base_url="https://api.example/v1", secret="")
    cfg = TurnLlmConfig(
        model=" openai/gpt-4o ",
        base_url="https://api.example/v1/",
        secret="sk-test",
        temperature=0.2,
    ).normalized()
    assert cfg.model == "openai/gpt-4o"
    assert cfg.base_url == "https://api.example/v1"
    assert cfg.secret == "sk-test"



def test_turn_llm_enable_thinking_merges_chat_template_kwargs():
    cfg = TurnLlmConfig(
        model="m",
        base_url="https://api.example/v1",
        secret="sk",
        enable_thinking=False,
        extra_body={"chat_template_kwargs": {"foo": 1}, "keep": True},
    ).normalized()
    assert cfg.extra_body == {
        "chat_template_kwargs": {"foo": 1, "enable_thinking": False},
        "keep": True,
    }
    cfg2 = TurnLlmConfig(
        model="m",
        base_url="https://api.example/v1",
        secret="sk",
        enable_thinking=True,
    ).normalized()
    assert cfg2.extra_body == {
        "chat_template_kwargs": {"enable_thinking": True},
    }
    cfg3 = TurnLlmConfig(
        model="m",
        base_url="https://api.example/v1",
        secret="sk",
    ).normalized()
    assert cfg3.extra_body is None


def test_turn_scope_carries_llm_ephemeral():
    scope = make_turn_scope(
        session_id="s1",
        llm={
            "model": "m",
            "base_url": "https://x/v1",
            "secret": "sekrit",
            "temperature": 0.1,
        },
    )
    assert scope.llm is not None
    assert scope.llm.secret == "sekrit"
    with bind_turn_scope(scope) as bound:
        assert bound.llm is not None
        assert bound.llm.model == "m"


def test_api_accepts_plain_mcp_headers(monkeypatch, mcp_keypair):
    from api import main as api_main
    import harness.turn as turn_mod

    alias, _keys = mcp_keypair
    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )
    graph = FakeSupportAgentGraph()
    ts = TurnService(session=hs, graph=graph)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "handle_turn", turn_mod.handle_turn)
    client = TestClient(api_main.app)
    r = client.post(
        "/v1/sessions",
        json={"system_prompt": "hi", "session_id": "plain-mcp", "mcp_servers": {}},
    )
    assert r.status_code == 200, r.text
    r2 = client.post(
        "/v1/turn",
        json={
            "text": "hello",
            "session_id": "plain-mcp",
            "mcp_headers": {"Authorization": "Bearer plain-token"},
        },
    )
    assert r2.status_code == 200, r2.text
    assert graph.run_calls == 1


def test_api_plain_overrides_sealed(monkeypatch, mcp_keypair):
    from api import main as api_main

    alias, _keys = mcp_keypair
    sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer sealed"})
    got = api_main._mcp_headers_or_400(
        alias,
        sealed,
        {"Authorization": "Bearer plain", "X-Extra": "1"},
    )
    assert got["Authorization"] == "Bearer plain"
    assert got["X-Extra"] == "1"


def test_api_turn_accepts_llm(monkeypatch):
    from api import main as api_main
    import harness.turn as turn_mod

    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )
    graph = FakeSupportAgentGraph()
    ts = TurnService(session=hs, graph=graph)
    captured: dict = {}

    orig = ts.handle

    def _wrap(*args, **kwargs):
        captured["llm"] = kwargs.get("llm")
        return orig(*args, **kwargs)

    monkeypatch.setattr(ts, "handle", _wrap)
    monkeypatch.setattr(turn_mod, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "handle_turn", lambda *a, **k: ts.handle(*a, **k))
    client = TestClient(api_main.app)
    client.post(
        "/v1/sessions",
        json={"system_prompt": "hi", "session_id": "llm-turn", "mcp_servers": {}},
    )
    r = client.post(
        "/v1/turn",
        json={
            "text": "hi",
            "session_id": "llm-turn",
            "llm": {
                "model": "openai/gpt-4o-mini",
                "base_url": "https://openrouter.ai/api/v1",
                "secret": "sk-live",
                "temperature": 0.0,
                "timeout": 30,
            },
        },
    )
    assert r.status_code == 200, r.text
    assert captured["llm"] is not None
    assert captured["llm"].secret == "sk-live"
    assert captured["llm"].model == "openai/gpt-4o-mini"
