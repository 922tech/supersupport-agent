"""delete_session: history + config + checkpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from harness.session import HarnessSession
from harness.turn import TurnService
from harness.repos.ledger import InMemorySessionLedgerRepository, LocalFileStore
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)
from tests.fake_graph import FakeSupportAgentGraph


def _session(tmp_path=None) -> HarnessSession:
    from pathlib import Path
    root = Path(tmp_path) if tmp_path is not None else Path("/tmp/ss-files-test")
    root = root / "files"
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
        ledger=InMemorySessionLedgerRepository(),
        file_store=LocalFileStore(root),
    )


def test_harness_delete_session_clears_history_config_checkpoints(tmp_path):
    hs = _session(tmp_path)
    hs.create_session(session_id="del-me", system_prompt="hi")
    hs.history.append("del-me", "user", "hello", user_id="u")
    hs.history.append("del-me", "assistant", "world", user_id="u")
    hs.checkpoint.append(
        "del-me",
        {"checkpoint_id": "cp1", "turn_index": 1, "status": "complete"},
    )

    counts = hs.delete_session("del-me")
    assert counts["history"] == 2
    assert counts["config"] == 1
    assert counts["checkpoints"] == 1
    assert counts.get("files", 0) == 0
    assert hs.get_session_config("del-me") is None
    msgs, total = hs.history.list_session("del-me")
    assert msgs == [] and total == 0
    assert hs.checkpoint.get_latest("del-me") is None

    # idempotent
    counts2 = hs.delete_session("del-me")
    assert counts2["history"] == 0 and counts2["config"] == 0 and counts2["checkpoints"] == 0
    assert counts2.get("files", 0) == 0


def test_api_delete_session(tmp_path, monkeypatch):
    from api import main as api_main

    hs = _session(tmp_path)
    hs.create_session(session_id="api-del", system_prompt="hi")
    hs.history.append("api-del", "user", "x", user_id="u")
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)

    client = TestClient(api_main.app)
    r = client.delete("/v1/sessions/api-del")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["session_id"] == "api-del"
    assert body["history"] == 1
    assert body["config"] == 1

    assert client.get("/v1/sessions/api-del").status_code == 404


def test_delete_session_rejects_empty_id(tmp_path):
    hs = _session(tmp_path)
    try:
        hs.delete_session("")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "session_id" in str(exc).lower() or "invalid" in str(exc).lower()
