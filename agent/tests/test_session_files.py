"""Session file metadata stubs (no blob store)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from harness.repos.ledger import (
    InMemorySessionLedgerRepository,
    build_file_meta,
    new_file_id,
)
from harness.session import HarnessSession
from harness.tools.catalog import files_delete, files_list, read_file_text
from harness.turn import TurnService
from harness.turn_scope import bind_turn_scope, make_turn_scope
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
        ledger=InMemorySessionLedgerRepository(),
    )


def test_list_and_soft_delete_metadata_only():
    hs = _hs()
    hs.create_session(session_id="s-files", system_prompt="hi")
    fid = new_file_id()
    meta = build_file_meta(
        name="notes.txt",
        mime="text/plain",
        size=12,
        url="https://cdn.example/notes.txt",
    )
    hs.ledger.upsert_file("s-files", fid, meta)

    listed = hs.list_files("s-files")
    assert len(listed) == 1
    assert listed[0]["file_id"] == fid
    assert listed[0]["url"] == "https://cdn.example/notes.txt"

    assert hs.delete_file("s-files", fid, soft=True) is True
    assert hs.list_files("s-files") == []
    assert hs.list_files("s-files", include_pending_delete=True)[0]["status"] == (
        "pending_delete"
    )


def test_tools_list_and_read_do_not_return_bytes(monkeypatch):
    from harness import clients as clients_mod

    hs = _hs()
    hs.create_session(session_id="s-tools", system_prompt="hi")
    fid = new_file_id()
    hs.ledger.upsert_file(
        "s-tools",
        fid,
        build_file_meta(
            name="a.txt",
            mime="text/plain",
            size=3,
            url="https://cdn.example/a.txt",
        ),
    )
    monkeypatch.setattr(clients_mod, "get_ledger_repo", lambda: hs.ledger)

    with bind_turn_scope(make_turn_scope(session_id="s-tools")):
        listed = files_list.invoke({})
        assert fid in listed
        assert "a.txt" in listed
        read = read_file_text.invoke({"file_id": fid})
        assert "NOT_STORED" in read
        assert "https://cdn.example/a.txt" in read
        deleted = files_delete.invoke({"file_id": fid})
        assert "pending_delete" in deleted

    assert hs.list_files("s-tools") == []



def test_api_list_files_no_upload_route():
    from api import main as api_main

    hs = _hs()
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    api_main.get_turn_service = lambda: ts  # type: ignore[assignment]
    hs.create_session(session_id="s-api", system_prompt="hi")
    fid = new_file_id()
    hs.ledger.upsert_file(
        "s-api",
        fid,
        build_file_meta(name="x.png", mime="image/png", size=1, url="https://cdn.example/x.png"),
    )

    client = TestClient(api_main.app)
    assert client.post("/v1/sessions/s-api/files").status_code in (404, 405, 422)
    r = client.get("/v1/sessions/s-api/files")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["session_id"] == "s-api"
    assert body["files"][0]["file_id"] == fid
    assert body["files"][0]["url"] == "https://cdn.example/x.png"
