"""Chat branches that actually happen: HITL reject/supersede, allowlist, auto, bad input."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from harness.cipher import encrypt_mcp_credentials
from harness.config import reset_settings
from harness.enums import ApprovalMode, CheckpointStatus, StreamEventType
from harness.hitl import ConfirmationRequired, ToolCategory
from harness.tools import call_mcp_tool
from harness.turn import TurnService
from harness.turn_scope import bind_turn_scope, make_turn_scope


def _ndjson(resp) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]


def _event(events: list[dict[str, Any]], typ: str) -> dict[str, Any] | None:
    return next((e for e in events if e.get("type") == typ), None)


@pytest.fixture
def api_client(turn_service, harness_session, monkeypatch, mcp_keypair):
    reset_settings()
    monkeypatch.setenv(
        "SESSION_DATA_DIR", str(harness_session._settings.session_data_dir)
    )
    import api.main as api_main
    import harness.session as session_mod
    import harness.turn as turn_mod

    monkeypatch.setattr(session_mod, "_session", harness_session)
    monkeypatch.setattr(turn_mod, "_service", turn_service)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: turn_service)
    with TestClient(api_main.app) as client:
        yield client, turn_service, mcp_keypair


def _ensure_session(client, sid: str) -> None:
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are SuperSupport test.",
            "mcp_servers": {"intro-calls": "https://mcp.example/intro/mcp"},
            "session_id": sid,
        },
    )
    assert r.status_code == 200, r.text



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

class TestChatBranchesE2E:
    def test_empty_utterance(self, api_client):
        client, turn_service, _kp = api_client
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        _ensure_session(client, "e2e-empty")
        r = client.post(
            "/v1/turn",
            json={"text": "   ", "session_id": "e2e-empty", "user_id": "u1"},
        )
        assert r.status_code == 200
        # Should not invoke the graph
        assert turn_service._graph.run_calls == 0  # type: ignore[attr-defined]
        assert (r.json().get("reply") or "").strip() != ""

    def test_duplicate_session_409(self, api_client):
        client, _ts, _kp = api_client
        _ensure_session(client, "e2e-dup")
        again = client.post(
            "/v1/sessions",
            json={
                "system_prompt": "x",
                "mcp_servers": {},
                "session_id": "e2e-dup",
            },
        )
        assert again.status_code == 409

    def test_bad_mcp_tools_rejected_by_api(self, api_client):
        client, _ts, _kp = api_client
        _ensure_session(client, "e2e-bad-tools")
        r = client.post(
            "/v1/turn",
            json={
                "text": "hi",
                "session_id": "e2e-bad-tools",
                "mcp_tools": ["not", "a", "dict"],
            },
        )
        assert r.status_code == 422

    def test_partial_credentials_400(self, api_client, mcp_keypair):
        client, turn_service, (alias, _) = api_client
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        _ensure_session(client, "e2e-partial-creds")
        r = client.post(
            "/v1/turn",
            json={
                "text": "hi",
                "session_id": "e2e-partial-creds",
                "mcp_key_alias": alias,
                # missing mcp_credentials
            },
        )
        assert r.status_code == 400

    def test_hitl_reject(self, api_client, monkeypatch, mcp_keypair):
        client, turn_service, (alias, _) = api_client
        graph = turn_service._graph
        pending = graph.set_pause()  # type: ignore[attr-defined]
        _ensure_session(client, "e2e-reject")
        sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})

        paused = client.post(
            "/v1/turn/stream",
            json={
                "text": "book it",
                "session_id": "e2e-reject",
                "user_id": "u1",
                "approval_mode": "confirm",
                "mcp_tools": {"intro-calls": ["book_slot"]},
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert _event(_ndjson(paused), StreamEventType.PAUSED)

        mock_client = MagicMock()
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "e2e-reject",
                "confirmation_id": pending.confirmation_id,
                "decision": "reject",
                "reject_reason": "user changed mind",
                "speak": False,
            },
        )
        events = _ndjson(resume)
        final = _event(events, StreamEventType.FINAL)
        assert final is not None
        assert "Booked" in final["reply"]
        mock_client.call_tool.assert_not_called()
        assert graph.last_tool_message is not None  # type: ignore[attr-defined]
        body = json.loads(str(graph.last_tool_message.content))  # type: ignore[attr-defined]
        assert body["error"] == "USER_REJECTED"
        assert "changed mind" in body["reason"]

    def test_supersede_pending_on_new_turn(self, api_client, mcp_keypair):
        client, turn_service, (alias, _) = api_client
        graph = turn_service._graph
        pending = graph.set_pause()  # type: ignore[attr-defined]
        _ensure_session(client, "e2e-supersede")
        sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})

        client.post(
            "/v1/turn/stream",
            json={
                "text": "book it",
                "session_id": "e2e-supersede",
                "user_id": "u1",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        latest = turn_service.session.checkpoint.get_latest("e2e-supersede")
        assert latest is not None
        assert latest["status"] == str(CheckpointStatus.AWAITING_CONFIRMATION)
        assert latest["confirmation_id"] == pending.confirmation_id

        # New user text while paused → supersede, then complete
        graph.set_complete()  # type: ignore[attr-defined]
        r = client.post(
            "/v1/turn",
            json={
                "text": "never mind, just say hi",
                "session_id": "e2e-supersede",
                "user_id": "u1",
                "speak": False,
            },
        )
        assert r.status_code == 200
        assert r.json()["reply"] == "Hello from harness."

        latest2 = turn_service.session.checkpoint.get_latest("e2e-supersede")
        assert latest2 is not None
        # Either superseded snapshot is latest, or a complete one after — pending must be gone
        pending_now = turn_service.session.get_pending_confirmation(
            "e2e-supersede", pending.confirmation_id
        )
        assert pending_now is None

    def test_resume_unknown_confirmation(self, api_client):
        client, turn_service, _kp = api_client
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        _ensure_session(client, "e2e-no-pending")
        r = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "e2e-no-pending",
                "confirmation_id": "does-not-exist",
                "decision": "approve",
                "speak": False,
            },
        )
        events = _ndjson(r)
        # TurnService returns a plain reply (no pending) as FINAL with that message
        final = _event(events, StreamEventType.FINAL)
        # or a non-stream style — resume is always NDJSON
        assert final is not None or any(
            "No pending" in str(e) for e in events
        )


class TestMcpToolGateInTurnScope:
    """What the model hits mid-chat when calling MCP tools under TurnScope."""

    def test_tool_not_available_this_turn(self, monkeypatch):
        mock = MagicMock()
        monkeypatch.setattr("harness.tools.mcp_client.get_mcp_client", lambda: mock)
        scope = make_turn_scope(
            session_id="s",
            mcp_tools={"intro-calls": ["book_slot"]},
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
        )
        with bind_turn_scope(scope):
            out = json.loads(
                call_mcp_tool.invoke(
                    {
                        "server": "intro-calls",
                        "tool_name": "cancel_slot",
                        "arguments_json": "{}",
                    }
                )
            )
        assert out["error"] == "TOOL_NOT_AVAILABLE_THIS_TURN"
        assert out["retry"] is False
        mock.call_tool.assert_not_called()

    def test_write_tool_pauses_under_confirm(self, monkeypatch):
        mock = MagicMock()
        mock.classify_tool.return_value = ToolCategory.WRITE
        monkeypatch.setattr("harness.tools.mcp_client.get_mcp_client", lambda: mock)
        scope = make_turn_scope(
            session_id="s",
            approval_mode=ApprovalMode.CONFIRM,
            mcp_tools="all",
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
        )
        with bind_turn_scope(scope):
            with pytest.raises(ConfirmationRequired) as ei:
                call_mcp_tool.invoke(
                    {
                        "server": "intro-calls",
                        "tool_name": "book_slot",
                        "arguments_json": '{"when":"tomorrow"}',
                    }
                )
        assert ei.value.pending.tool_name == "book_slot"
        mock.call_tool.assert_not_called()

    def test_write_tool_runs_under_auto(self, monkeypatch):
        mock = MagicMock()
        mock.classify_tool.return_value = ToolCategory.WRITE
        mock.call_tool.return_value = json.dumps({"ok": True})
        monkeypatch.setattr("harness.tools.mcp_client.get_mcp_client", lambda: mock)
        scope = make_turn_scope(
            session_id="s",
            approval_mode=ApprovalMode.AUTO,
            mcp_tools="all",
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
        )
        with bind_turn_scope(scope):
            out = call_mcp_tool.invoke(
                {
                    "server": "intro-calls",
                    "tool_name": "book_slot",
                    "arguments_json": "{}",
                }
            )
        assert json.loads(out)["ok"] is True
        mock.call_tool.assert_called_once()

    def test_read_tool_skips_confirm(self, monkeypatch):
        mock = MagicMock()
        mock.classify_tool.return_value = ToolCategory.READ
        mock.call_tool.return_value = json.dumps({"ok": True, "slots": []})
        monkeypatch.setattr("harness.tools.mcp_client.get_mcp_client", lambda: mock)
        scope = make_turn_scope(
            session_id="s",
            approval_mode=ApprovalMode.CONFIRM,
            mcp_tools="all",
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
        )
        with bind_turn_scope(scope):
            out = json.loads(
                call_mcp_tool.invoke(
                    {
                        "server": "intro-calls",
                        "tool_name": "list_slots",
                        "arguments_json": "{}",
                    }
                )
            )
        assert out["ok"] is True
        mock.call_tool.assert_called_once()
