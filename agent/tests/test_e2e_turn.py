"""E2E: session → chat turn → HITL pause → resume with re-sent sealed creds."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from harness.cipher import encrypt_mcp_credentials
from harness.config import reset_settings
from harness.enums import CheckpointStatus, StreamEventType
from harness.turn import TurnService, get_turn_service


@pytest.fixture
def api_client(
    turn_service: TurnService,
    harness_session,
    monkeypatch: pytest.MonkeyPatch,
    mcp_keypair,
):
    """FastAPI client with in-memory harness + fake graph."""
    reset_settings()
    monkeypatch.setenv("SESSION_DATA_DIR", str(harness_session._settings.session_data_dir))

    # Point API singletons at our fixtures
    import harness.session as session_mod
    import harness.turn as turn_mod
    import api.main as api_main

    monkeypatch.setattr(session_mod, "_session", harness_session)
    monkeypatch.setattr(turn_mod, "_service", turn_service)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: turn_service)

    app = api_main.app
    with TestClient(app) as client:
        yield client, turn_service, mcp_keypair


def _ndjson(resp) -> list[dict[str, Any]]:
    lines = [ln for ln in resp.text.splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]



def _patch_resume_mcp(monkeypatch, mock_client):
    """Resume constructs McpClient(servers=..., headers=...) directly."""
    import harness.tools.mcp_client as mcp_mod

    class _Fake:
        def __init__(self, *args, **kwargs):
            pass

        def call_tool(self, *args, **kwargs):
            return mock_client.call_tool(*args, **kwargs)

        def validate_tool_arguments(self, *args, **kwargs):
            return mock_client.validate_tool_arguments(*args, **kwargs)

    monkeypatch.setattr(mcp_mod, "McpClient", _Fake)

class TestChatTurnE2E:
    def test_session_then_complete_turn(self, api_client):
        client, turn_service, _kp = api_client
        turn_service._graph.set_complete()  # type: ignore[attr-defined]

        created = client.post(
            "/v1/sessions",
            json={
                "system_prompt": "You are SuperSupport test.",
                "mcp_servers": {
                    "intro-calls": "https://mcp.example/intro/mcp"
                },
                "session_id": "e2e-complete-1",
            },
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["session_id"] == "e2e-complete-1"
        assert body["mcp_servers"]["intro-calls"].endswith("/mcp")

        got = client.get("/v1/sessions/e2e-complete-1")
        assert got.status_code == 200
        assert got.json()["mcp_servers"]["intro-calls"].endswith("/mcp")

        turn = client.post(
            "/v1/turn",
            json={
                "text": "hi",
                "session_id": "e2e-complete-1",
                "user_id": "user-1",
                "mcp_tools": "all",
            },
        )
        assert turn.status_code == 200, turn.text
        assert turn.json()["reply"] == "Hello from harness."
        assert turn.json()["session_id"] == "e2e-complete-1"

    def test_stream_pause_and_resume_with_creds(self, api_client, monkeypatch):
        client, turn_service, (alias, _keys) = api_client
        graph = turn_service._graph
        pending = graph.set_pause()  # type: ignore[attr-defined]

        # Session + sealed headers for the turn that will pause
        client.post(
            "/v1/sessions",
            json={
                "system_prompt": "You are SuperSupport test.",
                "mcp_servers": {
                    "intro-calls": "https://mcp.example/intro/mcp"
                },
                "session_id": "e2e-hitl-1",
            },
        )
        headers = {"Authorization": "Bearer nest-token"}
        sealed = encrypt_mcp_credentials(alias, headers)

        stream = client.post(
            "/v1/turn/stream",
            json={
                "text": "book me a slot",
                "session_id": "e2e-hitl-1",
                "user_id": "user-1",
                "approval_mode": "confirm",
                "mcp_tools": {"intro-calls": ["book_slot"]},
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert stream.status_code == 200, stream.text
        events = _ndjson(stream)
        types = [e.get("type") for e in events]
        assert StreamEventType.PAUSED in types or "paused" in types
        paused = next(
            e
            for e in events
            if e.get("type") in (StreamEventType.PAUSED, "paused")
        )
        assert paused["session_id"] == "e2e-hitl-1"
        assert paused["confirmation_id"] == pending.confirmation_id

        # Checkpoint must not contain secrets; must keep tools + mcp_auth
        latest = turn_service.session.checkpoint.get_latest("e2e-hitl-1")
        assert latest is not None
        assert latest.get("status") == str(CheckpointStatus.AWAITING_CONFIRMATION)
        assert latest.get("mcp_tools") == {"intro-calls": ["book_slot"]}
        assert latest.get("mcp_auth") is True
        for secret in ("mcp_headers", "mcp_credentials", "mcp_key_alias"):
            assert secret not in latest

        # Resume without creds must fail (mcp_auth)
        bad = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "e2e-hitl-1",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "speak": False,
            },
        )
        bad_events = _ndjson(bad)
        assert any(
            e.get("type") in (StreamEventType.ERROR, "error") for e in bad_events
        )

        # Re-seal fresh headers (simulates Nest re-sending) and approve
        sealed2 = encrypt_mcp_credentials(
            alias, {"Authorization": "Bearer resume-token"}
        )
        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps(
            {"ok": True, "booked": True}
        )
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "e2e-hitl-1",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed2,
                "speak": False,
            },
        )
        assert resume.status_code == 200, resume.text
        resume_events = _ndjson(resume)
        final = next(
            (
                e
                for e in resume_events
                if e.get("type") in (StreamEventType.FINAL, "final")
            ),
            None,
        )
        assert final is not None
        assert "Booked" in final["reply"]
        mock_client.call_tool.assert_called_once()
        args = mock_client.call_tool.call_args
        assert args[0][0] == "intro-calls"
        assert args[0][1] == "book_slot"
        assert graph.continue_calls == 1  # type: ignore[attr-defined]
        # Tool result carried the MCP output into the graph
        assert graph.last_tool_message is not None  # type: ignore[attr-defined]
        assert "booked" in str(graph.last_tool_message.content)  # type: ignore[attr-defined]

    def test_openapi_deterministic(self, api_client):
        client, _ts, _kp = api_client
        a = client.get("/openapi.json").json()
        # Clear cache and fetch again via a fresh schema build
        import api.main as api_main

        api_main.app.openapi_schema = None
        b = client.get("/openapi.json").json()
        assert a == b
        assert list(a["paths"]) == sorted(a["paths"])
        assert "McpTools" in a["components"]["schemas"]
        assert "McpServers" in a["components"]["schemas"]
