"""HITL resume claim edge cases: double-click, replay, TTL timeout, reject claim."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from harness.cipher import encrypt_mcp_credentials
from harness.enums import CheckpointStatus, StreamEventType
from harness.hitl import ResumeClaim
from harness.turn import TurnService


def _ndjson(resp):
    lines = [ln for ln in resp.text.splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def _event(events, typ):
    want = typ.value if hasattr(typ, "value") else typ
    for e in events:
        if e.get("type") == want:
            return e
    return None


def _ensure_session(client, sid: str) -> None:
    r = client.post(
        "/v1/sessions",
        json={
            "system_prompt": "You are SuperSupport test.",
            "mcp_servers": {"intro-calls": "https://mcp.example/intro/mcp"},
            "session_id": sid,
        },
    )
    assert r.status_code in (200, 201), r.text


def _pause(client, alias: str, sid: str, turn_service: TurnService):
    graph = turn_service._graph
    pending = graph.set_pause()  # type: ignore[attr-defined]
    sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})
    paused = client.post(
        "/v1/turn/stream",
        json={
            "text": "book it",
            "session_id": sid,
            "user_id": "u1",
            "approval_mode": "confirm",
            "mcp_tools": {"intro-calls": ["book_slot"]},
            "mcp_key_alias": alias,
            "mcp_credentials": sealed,
            "speak": False,
        },
    )
    assert paused.status_code == 200, paused.text
    assert _event(_ndjson(paused), StreamEventType.PAUSED)
    return pending, sealed


@pytest.fixture
def api_client(turn_service, harness_session, monkeypatch, mcp_keypair):
    from fastapi.testclient import TestClient

    from harness.config import reset_settings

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


class TestResumeClaim:
    def test_resume_claim_is_expired(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
        claim = ResumeClaim.create(
            confirmation_id="c1", session_id="s1", created_at=past
        )
        assert claim.is_expired(5) is True
        assert claim.is_expired(10_000) is False
        body = json.loads(ResumeClaim.timed_out_tool_payload())
        assert body["error"] == "TIMED_OUT"

    def test_double_claim_second_in_progress(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause(client, alias, "claim-dbl", turn_service)

        # Pre-claim as if another request already won.
        assert turn_service.session.try_claim_resume(
            pending.confirmation_id, "claim-dbl"
        )

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps({"ok": True})
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-dbl",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        events = _ndjson(resume)
        final = _event(events, StreamEventType.FINAL)
        assert final is not None
        assert "in progress" in (final.get("reply") or "").lower()
        mock_client.call_tool.assert_not_called()

    def test_second_resume_replays_without_mcp(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause(client, alias, "claim-replay", turn_service)

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps(
            {"ok": True, "booked": True}
        )
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)

        first = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-replay",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        first_final = _event(_ndjson(first), StreamEventType.FINAL)
        assert first_final is not None
        assert mock_client.call_tool.call_count == 1
        reply1 = first_final["reply"]

        second = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-replay",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        second_final = _event(_ndjson(second), StreamEventType.FINAL)
        assert second_final is not None
        assert second_final["reply"] == reply1
        assert mock_client.call_tool.call_count == 1

        latest = turn_service.session.checkpoint.get_latest_for_confirmation(
            "claim-replay", pending.confirmation_id
        )
        assert latest is not None
        assert latest.get("status") == str(CheckpointStatus.COMPLETE)

    def test_reject_also_claims(self, api_client, monkeypatch):
        client, turn_service, (alias, _) = api_client
        pending, _sealed = _pause(client, alias, "claim-reject", turn_service)

        mock_client = MagicMock()
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)

        first = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-reject",
                "confirmation_id": pending.confirmation_id,
                "decision": "reject",
                "reject_reason": "nope",
                "speak": False,
            },
        )
        assert _event(_ndjson(first), StreamEventType.FINAL)
        mock_client.call_tool.assert_not_called()
        assert turn_service.session.get_resume_claim(pending.confirmation_id)

        second = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-reject",
                "confirmation_id": pending.confirmation_id,
                "decision": "reject",
                "reject_reason": "again",
                "speak": False,
            },
        )
        second_final = _event(_ndjson(second), StreamEventType.FINAL)
        assert second_final is not None
        # Replay completed outcome — graph continue not invoked again with new reject.
        assert turn_service._graph.continue_calls == 1  # type: ignore[attr-defined]

    def test_timeout_after_ttl_emits_event(self, api_client, monkeypatch):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause(client, alias, "claim-ttl", turn_service)

        # Simulate crashed winner: claim exists, still awaiting, past TTL.
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        claim = ResumeClaim.create(
            confirmation_id=pending.confirmation_id,
            session_id="claim-ttl",
            created_at=past,
        )
        assert turn_service.session.resume_claims.try_claim(claim)
        # Settings is frozen.
        object.__setattr__(turn_service._settings, "resume_claim_ttl_seconds", 1)

        mock_client = MagicMock()
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-ttl",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        events = _ndjson(resume)
        timed = _event(events, StreamEventType.TOOL_TIMED_OUT)
        assert timed is not None
        assert "verify" in (timed.get("message") or "").lower()
        assert _event(events, StreamEventType.FINAL) is not None
        mock_client.call_tool.assert_not_called()

        graph = turn_service._graph
        assert graph.last_tool_message is not None  # type: ignore[attr-defined]
        body = json.loads(str(graph.last_tool_message.content))  # type: ignore[attr-defined]
        assert body["error"] == "TIMED_OUT"

    def test_session_state_recovers_pending(self, api_client):
        client, turn_service, (alias, _) = api_client
        _ensure_session(client, "claim-state")
        pending, _sealed = _pause(client, alias, "claim-state", turn_service)

        missing = client.get("/v1/sessions/does-not-exist/state")
        assert missing.status_code == 404

        idle = client.get("/v1/sessions/claim-state/state")
        # session exists from _pause/_ensure path — awaiting after pause
        assert idle.status_code == 200, idle.text
        body = idle.json()
        assert body["session_id"] == "claim-state"
        assert body["status"] == str(CheckpointStatus.AWAITING_CONFIRMATION)
        assert body["confirmation_id"] == pending.confirmation_id
        assert body["pending"] is not None
        assert body["pending"]["tool_name"] == pending.tool_name

        # After supersede / new complete turn, pending clears from latest state.
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})
        nxt = client.post(
            "/v1/turn/stream",
            json={
                "text": "never mind",
                "session_id": "claim-state",
                "user_id": "u1",
                "approval_mode": "confirm",
                "mcp_tools": {"intro-calls": ["book_slot"]},
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert nxt.status_code == 200, nxt.text
        after = client.get("/v1/sessions/claim-state/state")
        assert after.status_code == 200
        after_body = after.json()
        assert after_body["status"] == str(CheckpointStatus.COMPLETE)
        assert after_body["pending"] is None
        assert after_body["confirmation_id"] == ""


class TestResumeArgumentOverride:
    def test_approve_uses_overridden_arguments(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause(client, alias, "claim-args-ok", turn_service)

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps({"ok": True})
        mock_client.validate_tool_arguments.return_value = None
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)
        monkeypatch.setattr("api.main.get_turn_service", lambda: turn_service)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-args-ok",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "arguments": {"when": "friday", "party_size": 2},
                "speak": False,
            },
        )
        assert resume.status_code == 200, resume.text
        mock_client.validate_tool_arguments.assert_called()
        mock_client.call_tool.assert_called_once()
        args = mock_client.call_tool.call_args
        assert args[0][0] == pending.server
        assert args[0][1] == pending.tool_name
        assert args[0][2] == {"when": "friday", "party_size": 2}

    def test_invalid_arguments_returns_400_without_claim(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause(client, alias, "claim-args-bad", turn_service)

        mock_client = MagicMock()
        mock_client.validate_tool_arguments.side_effect = ValueError(
            "Invalid tool arguments: 'when' is a required property"
        )
        monkeypatch.setattr("harness.turn.get_mcp_client", lambda: mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "claim-args-bad",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "arguments": {"party_size": 2},
                "speak": False,
            },
        )
        assert resume.status_code == 400, resume.text
        assert "Invalid tool arguments" in resume.text
        mock_client.call_tool.assert_not_called()
        assert (
            turn_service.session.get_resume_claim(pending.confirmation_id)
            is None
        )


class TestMcpValidateToolArguments:
    def test_jsonschema_rejects_missing_required(self):
        from harness.tools.mcp_client import McpClient

        client = McpClient(
            servers={"intro-calls": "https://mcp.example/intro/mcp"}
        )
        url = client.resolve("intro-calls")
        client._tool_catalog[url] = {
            "book_slot": {
                "name": "book_slot",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "when": {"type": "string"},
                        "party_size": {"type": "integer"},
                    },
                    "required": ["when"],
                },
            }
        }
        client.validate_tool_arguments(
            "intro-calls", "book_slot", {"when": "friday"}
        )
        with pytest.raises(ValueError, match="Invalid tool arguments"):
            client.validate_tool_arguments(
                "intro-calls", "book_slot", {"party_size": 2}
            )

    def test_missing_descriptor_is_not_an_error(self):
        from harness.hitl import ToolCategory
        from harness.tools.mcp_client import McpClient

        client = McpClient(
            servers={"intro-calls": "https://mcp.example/intro/mcp"}
        )
        url = client.resolve("intro-calls")
        client._tool_catalog[url] = {}  # listed, but tool absent
        # no raise — validate skips; classify treats as unsafe
        client.validate_tool_arguments("intro-calls", "book_slot", {"when": "x"})
        assert client.classify_tool("intro-calls", "book_slot") == ToolCategory.UNKNOWN
