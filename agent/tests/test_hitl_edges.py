"""HITL / resume edge cases that FakeGraph+instant stores previously hid."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from harness.cipher import encrypt_mcp_credentials
from harness.config import reset_settings
from harness.enums import ApprovalMode, CheckpointStatus, StreamEventType
from harness.hitl import (
    ConfirmationRequired,
    PendingConfirmation,
    ToolCategory,
    category_from_tool_descriptor,
    needs_confirmation,
)
from harness.session import HarnessSession
from harness.tools import call_mcp_tool
from harness.turn import TurnService
from harness.turn_scope import bind_turn_scope, make_turn_scope
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryHistoryRepository,
    InMemoryResumeClaimRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
    LaggyCheckpointRepository,
    NullLtmRepository,
)


def _ndjson(resp) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]


def _event(events: list[dict[str, Any]], typ: str) -> dict[str, Any] | None:
    want = typ.value if hasattr(typ, "value") else typ
    return next((e for e in events if e.get("type") == want), None)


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


@pytest.fixture
def laggy_session(session_dir, mcp_keypair) -> HarnessSession:
    _ = session_dir, mcp_keypair
    reset_settings()
    from harness.checkpoint_worker import CheckpointPersistWorker
    from harness.history_worker import HistoryPersistWorker
    from harness.ltm_worker import LtmUpdateWorker

    history = InMemoryHistoryRepository()
    checkpoint = LaggyCheckpointRepository()
    return HarnessSession(
        history=history,
        memory=InMemorySessionMemory(),
        ltm=NullLtmRepository(),
        checkpoint=checkpoint,
        resume_claims=InMemoryResumeClaimRepository(),
        session_configs=InMemorySessionConfigRepository(),
        history_worker=HistoryPersistWorker(history),
        ltm_worker=LtmUpdateWorker(NullLtmRepository()),
        checkpoint_worker=CheckpointPersistWorker(checkpoint),
    )


@pytest.fixture
def laggy_api(laggy_session, monkeypatch, mcp_keypair):
    reset_settings()
    graph = FakeSupportAgentGraph()
    turn_service = TurnService(session=laggy_session, graph=graph)
    monkeypatch.setenv(
        "SESSION_DATA_DIR", str(laggy_session._settings.session_data_dir)
    )
    import api.main as api_main
    import harness.session as session_mod
    import harness.turn as turn_mod

    monkeypatch.setattr(session_mod, "_session", laggy_session)
    monkeypatch.setattr(turn_mod, "_service", turn_service)
    monkeypatch.setattr(api_main, "get_turn_service", lambda: turn_service)
    with TestClient(api_main.app) as client:
        yield client, turn_service, mcp_keypair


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


def _pause_stream(client, alias: str, sid: str, turn_service: TurnService):
    graph = turn_service._graph
    pending = graph.set_pause()  # type: ignore[attr-defined]
    sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})
    _ensure_session(client, sid)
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

class TestLaggyCheckpointResume:
    def test_pause_refresh_makes_resume_findable(self, laggy_api, monkeypatch):
        client, turn_service, (alias, _) = laggy_api
        pending, sealed = _pause_stream(
            client, alias, "lag-resume", turn_service
        )
        # Without refresh=True on begin_confirmation, laggy store would miss this.
        loaded = turn_service.session.resolve_awaiting_confirmation(
            "lag-resume", pending.confirmation_id
        )
        assert loaded is not None

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps({"ok": True})
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "lag-resume",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert _event(_ndjson(resume), StreamEventType.FINAL) is not None
        mock_client.call_tool.assert_called_once()


class TestChainedConfirmation:
    def test_second_pause_completes_first_cid(self, api_client, monkeypatch):
        client, turn_service, (alias, _) = api_client
        graph = turn_service._graph
        pending, sealed = _pause_stream(
            client, alias, "chain-hitl", turn_service
        )
        cid2_pending = graph.set_pause_on_continue(  # type: ignore[attr-defined]
            tool_name="cancel_slot",
            arguments={"id": "42"},
        )

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps({"ok": True, "booked": True})
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "chain-hitl",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        events = _ndjson(resume)
        paused = _event(events, StreamEventType.PAUSED)
        assert paused is not None
        assert paused["confirmation_id"] == cid2_pending.confirmation_id
        assert _event(events, StreamEventType.CONFIRMATION_REQUIRED) is not None

        snap1 = turn_service.session.get_confirmation_checkpoint(
            "chain-hitl", pending.confirmation_id
        )
        assert snap1 is not None
        assert snap1["status"] == str(CheckpointStatus.COMPLETE)

        # Old cid must not call MCP again.
        again = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "chain-hitl",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        again_final = _event(_ndjson(again), StreamEventType.FINAL)
        assert again_final is not None
        assert mock_client.call_tool.call_count == 1

        state = client.get("/v1/sessions/chain-hitl/state").json()
        assert state["confirmation_id"] == cid2_pending.confirmation_id
        assert state["status"] == str(CheckpointStatus.AWAITING_CONFIRMATION)


class TestSupersedeResume:
    def test_resume_superseded_cid_does_not_call_mcp(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause_stream(
            client, alias, "super-resume", turn_service
        )
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        r = client.post(
            "/v1/turn",
            json={
                "text": "never mind",
                "session_id": "super-resume",
                "user_id": "u1",
                "speak": False,
            },
        )
        assert r.status_code == 200

        mock_client = MagicMock()
        _patch_resume_mcp(monkeypatch, mock_client)
        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "super-resume",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        final = _event(_ndjson(resume), StreamEventType.FINAL)
        assert final is not None
        assert "superseded" in (final.get("reply") or "").lower()
        mock_client.call_tool.assert_not_called()


class TestNonStreamPause:
    def test_non_stream_turn_returns_confirmation_id(self, api_client):
        client, turn_service, (alias, _) = api_client
        pending = turn_service._graph.set_pause()  # type: ignore[attr-defined]
        sealed = encrypt_mcp_credentials(alias, {"Authorization": "Bearer t"})
        _ensure_session(client, "ns-pause")
        r = client.post(
            "/v1/turn",
            json={
                "text": "book it",
                "session_id": "ns-pause",
                "user_id": "u1",
                "approval_mode": "confirm",
                "mcp_tools": {"intro-calls": ["book_slot"]},
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == str(CheckpointStatus.AWAITING_CONFIRMATION)
        assert body["confirmation_id"] == pending.confirmation_id
        assert body["pending"] is not None
        assert body["pending"]["tool_name"] == pending.tool_name


class TestToolsNodeParallelPause:
    def test_confirmation_stops_remaining_tool_calls(self):
        from harness.graph import SupportAgentGraph

        ran: list[str] = []

        class _Tool:
            def __init__(self, name: str, fn):
                self.name = name
                self._fn = fn

            def invoke(self, args):
                return self._fn(args)

        def ok(_args):
            ran.append("kb")
            return '{"ok": true}'

        def pause(_args):
            ran.append("mcp")
            raise ConfirmationRequired(
                PendingConfirmation.create(
                    server="intro-calls",
                    tool_name="book_slot",
                    arguments={"when": "tomorrow"},
                    category=ToolCategory.WRITE,
                )
            )

        g = object.__new__(SupportAgentGraph)
        g._tools_for_turn = lambda: [  # type: ignore[method-assign]
            _Tool("retrieve_kb", ok),
            _Tool("call_mcp_tool", pause),
        ]

        # MCP first → KB must not run
        ai = AIMessage(
            content="",
            tool_calls=[
                {"id": "c1", "name": "call_mcp_tool", "args": {}},
                {"id": "c2", "name": "retrieve_kb", "args": {}},
            ],
        )
        out = SupportAgentGraph._tools_node(g, {"messages": [ai]})
        assert out["status"] == CheckpointStatus.AWAITING_CONFIRMATION
        assert ran == ["mcp"]
        assert out.get("messages") == []  # no prior tool msgs completed

        ran.clear()
        # KB first → runs, then pause (KB message retained)
        ai2 = AIMessage(
            content="",
            tool_calls=[
                {"id": "c2", "name": "retrieve_kb", "args": {}},
                {"id": "c1", "name": "call_mcp_tool", "args": {}},
            ],
        )
        out2 = SupportAgentGraph._tools_node(g, {"messages": [ai2]})
        assert out2["status"] == CheckpointStatus.AWAITING_CONFIRMATION
        assert ran == ["kb", "mcp"]
        assert len(out2.get("messages") or []) == 1
        assert isinstance(out2["messages"][0], ToolMessage)


class TestCallMcpValidateBeforePause:
    def test_invalid_args_do_not_raise_confirmation(self, monkeypatch):
        mock = MagicMock()
        mock.classify_tool.return_value = ToolCategory.WRITE
        mock.validate_tool_arguments.side_effect = ValueError("missing when")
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
                        "tool_name": "book_slot",
                        "arguments_json": '{"party_size": 2}',
                    }
                )
            )
        assert out["error"] == "INVALID_ARGUMENTS"
        mock.call_tool.assert_not_called()

    def test_bad_arguments_json(self, monkeypatch):
        mock = MagicMock()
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
                        "tool_name": "book_slot",
                        "arguments_json": "not-json",
                    }
                )
            )
        assert "BAD_ARGUMENTS_JSON" in out["error"]
        mock.call_tool.assert_not_called()


class TestEmptyArgumentsOverride:
    def test_empty_object_keeps_pending_arguments(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause_stream(
            client, alias, "empty-args", turn_service
        )
        assert pending.arguments == {"when": "tomorrow"}

        mock_client = MagicMock()
        mock_client.call_tool.return_value = json.dumps({"ok": True})
        mock_client.validate_tool_arguments.return_value = None
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "empty-args",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "arguments": {},
                "speak": False,
            },
        )
        assert resume.status_code == 200, resume.text
        assert _event(_ndjson(resume), StreamEventType.FINAL)
        mock_client.validate_tool_arguments.assert_not_called()
        args = mock_client.call_tool.call_args[0][2]
        assert args == {"when": "tomorrow"}


class TestMcpFailAfterClaim:
    def test_mcp_exception_still_completes_checkpoint(
        self, api_client, monkeypatch
    ):
        client, turn_service, (alias, _) = api_client
        pending, sealed = _pause_stream(
            client, alias, "mcp-fail", turn_service
        )
        mock_client = MagicMock()
        mock_client.call_tool.side_effect = RuntimeError("MCP down")
        _patch_resume_mcp(monkeypatch, mock_client)

        resume = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "mcp-fail",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        events = _ndjson(resume)
        assert _event(events, StreamEventType.FINAL) is not None
        body = json.loads(
            str(turn_service._graph.last_tool_message.content)  # type: ignore[attr-defined]
        )
        assert "MCP down" in body["error"]

        snap = turn_service.session.get_confirmation_checkpoint(
            "mcp-fail", pending.confirmation_id
        )
        assert snap is not None
        assert snap["status"] == str(CheckpointStatus.COMPLETE)

        # Replay must not call MCP again.
        again = client.post(
            "/v1/turn/resume",
            json={
                "session_id": "mcp-fail",
                "confirmation_id": pending.confirmation_id,
                "decision": "approve",
                "mcp_key_alias": alias,
                "mcp_credentials": sealed,
                "speak": False,
            },
        )
        assert _event(_ndjson(again), StreamEventType.FINAL)
        assert mock_client.call_tool.call_count == 1


class TestCategoryFailClosed:
    def test_needs_confirmation_matrix(self):
        assert needs_confirmation(ToolCategory.READ, ApprovalMode.CONFIRM) is False
        assert needs_confirmation(ToolCategory.WRITE, ApprovalMode.CONFIRM) is True
        assert needs_confirmation(ToolCategory.DESTRUCTIVE, ApprovalMode.CONFIRM) is True
        assert needs_confirmation(ToolCategory.UNKNOWN, ApprovalMode.CONFIRM) is True
        assert needs_confirmation(ToolCategory.WRITE, ApprovalMode.AUTO) is False
        assert needs_confirmation(ToolCategory.UNKNOWN, ApprovalMode.AUTO) is False

    def test_category_from_descriptor_hints(self):
        assert (
            category_from_tool_descriptor(
                {"annotations": {"readOnlyHint": True}}
            )
            == ToolCategory.READ
        )
        assert (
            category_from_tool_descriptor(
                {"annotations": {"destructiveHint": True}}
            )
            == ToolCategory.DESTRUCTIVE
        )
        assert (
            category_from_tool_descriptor(
                {"_meta": {"dentalpin": {"category": "write"}}}
            )
            == ToolCategory.WRITE
        )
        assert category_from_tool_descriptor({"name": "book_slot"}) == ToolCategory.UNKNOWN

    def test_unknown_pauses_under_confirm(self, monkeypatch):
        mock = MagicMock()
        mock.classify_tool.return_value = ToolCategory.UNKNOWN
        monkeypatch.setattr("harness.tools.mcp_client.get_mcp_client", lambda: mock)
        scope = make_turn_scope(
            session_id="s",
            approval_mode=ApprovalMode.CONFIRM,
            mcp_tools="all",
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
        )
        with bind_turn_scope(scope):
            with pytest.raises(ConfirmationRequired):
                call_mcp_tool.invoke(
                    {
                        "server": "intro-calls",
                        "tool_name": "mystery",
                        "arguments_json": "{}",
                    }
                )
        mock.call_tool.assert_not_called()


class TestPauseHistory:
    def test_history_empty_while_paused(self, api_client):
        client, turn_service, (alias, _) = api_client
        _pause_stream(client, alias, "hist-pause", turn_service)
        hist = client.get("/v1/sessions/hist-pause/history")
        assert hist.status_code == 200
        assert hist.json()["total"] == 0
        assert hist.json()["messages"] == []

    def test_supersede_then_complete_has_new_turn_only(self, api_client):
        client, turn_service, (alias, _) = api_client
        _pause_stream(client, alias, "hist-super", turn_service)
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        r = client.post(
            "/v1/turn",
            json={
                "text": "never mind just hi",
                "session_id": "hist-super",
                "user_id": "u1",
                "speak": False,
            },
        )
        assert r.status_code == 200
        # History worker is async — drain by reading via session (in-memory sync append through worker thread).
        import time

        rows = []
        for _ in range(50):
            rows, total = turn_service.session.list_history(
                "hist-super", visible_only=True
            )
            if total >= 2:
                break
            time.sleep(0.02)
        contents = [m.content for m in rows]
        assert "never mind just hi" in contents
        # Original paused utterance is not in history (checkpoint-only until commit).
        assert "book it" not in contents


class TestRowsFromTurn:
    def test_pairs_tool_calls_and_appends_final_reply(self):
        from harness.session import HarnessSession

        ai_tools = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "c1",
                    "name": "call_mcp_tool",
                    "args": {"server": "x"},
                    "type": "tool_call",
                }
            ],
        )
        tool = ToolMessage(content='{"ok":true}', tool_call_id="c1", name="call_mcp_tool")
        ai_final = AIMessage(content="done")
        rows = HarnessSession.rows_from_turn(
            "hi", [ai_tools, tool, ai_final], "done"
        )
        assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
        assert json.loads(rows[1].tool_calls_json)[0]["id"] == "c1"
        assert rows[2].tool_call_id == "c1"
        assert rows[3].content == "done"

    def test_appends_reply_when_no_final_assistant(self):
        from harness.session import HarnessSession

        ai_tools = AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "list_pages", "args": {}}],
        )
        tool = ToolMessage(content="[]", tool_call_id="c1", name="list_pages")
        rows = HarnessSession.rows_from_turn("hi", [ai_tools, tool], "fallback reply")
        assert rows[-1].role == "assistant"
        assert rows[-1].content == "fallback reply"
