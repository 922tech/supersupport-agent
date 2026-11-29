"""Session files: ledger pointers + local blob store + API size cap."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient

from harness.repos.ledger import InMemorySessionLedgerRepository, LocalFileStore
from harness.session import HarnessSession
from harness.turn import TurnService
from tests.fake_graph import FakeSupportAgentGraph
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)
from harness.tools.catalog import files_delete, files_list, read_file_text
from harness.turn_scope import bind_turn_scope, make_turn_scope
from harness import clients as clients_mod


def _hs(tmp_path) -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
        ledger=InMemorySessionLedgerRepository(),
        file_store=LocalFileStore(tmp_path / "files"),
    )


def test_register_list_read_soft_delete(tmp_path):
    hs = _hs(tmp_path)
    hs.create_session(session_id="s-files", system_prompt="hi")
    fid, meta = hs.register_file(
        "s-files",
        name="note.txt",
        mime="text/plain",
        data=b"hello files",
    )
    assert fid.startswith("f_")
    assert meta.size == 11
    listed = hs.list_files("s-files")
    assert len(listed) == 1 and listed[0]["file_id"] == fid
    got_meta, raw = hs.read_file("s-files", fid)
    assert got_meta.name == "note.txt" and raw == b"hello files"
    assert hs.delete_file("s-files", fid, soft=True) is True
    assert hs.list_files("s-files") == []
    assert hs.list_files("s-files", include_pending_delete=True)[0]["status"] == (
        "pending_delete"
    )


def test_harness_accepts_large_blob_no_api_cap(tmp_path):
    """Size limit is API concern — harness stores whatever bytes it is given."""
    hs = _hs(tmp_path)
    hs.create_session(session_id="s-big", system_prompt="hi")
    blob = b"x" * (2 * 1024 * 1024)
    fid, meta = hs.register_file(
        "s-big", name="big.bin", mime="application/octet-stream", data=blob
    )
    assert meta.size == len(blob)
    assert hs.read_file("s-big", fid)[1] == blob


def test_delete_session_purges_blobs(tmp_path):
    hs = _hs(tmp_path)
    hs.create_session(session_id="s-purge", system_prompt="hi")
    hs.register_file("s-purge", name="a.txt", mime="text/plain", data=b"a")
    counts = hs.delete_session("s-purge")
    assert counts["files"] == 1
    assert hs.list_files("s-purge", include_pending_delete=True) == []


def test_tools_files_list_read_delete(tmp_path, monkeypatch):
    hs = _hs(tmp_path)
    hs.create_session(session_id="s-tools", system_prompt="hi")
    fid, _ = hs.register_file(
        "s-tools", name="a.txt", mime="text/plain", data=b"tool-body"
    )
    monkeypatch.setattr(clients_mod, "get_ledger_repo", lambda: hs.ledger)
    monkeypatch.setattr(clients_mod, "get_file_store", lambda: hs.file_store)
    with bind_turn_scope(make_turn_scope(session_id="s-tools", user_id="u")):
        listed = files_list.invoke({})
        assert fid in listed and "a.txt" in listed
        read = read_file_text.invoke({"file_id": fid})
        assert "tool-body" in read
        deleted = files_delete.invoke({"file_id": fid})
        assert "pending_delete" in deleted
    assert hs.list_files("s-tools") == []


def test_api_upload_list_delete_and_size_cap(tmp_path, monkeypatch):
    from api import main as api_main

    hs = _hs(tmp_path)
    hs.create_session(session_id="api-files", system_prompt="hi")
    ts = TurnService(session=hs, graph=FakeSupportAgentGraph())
    monkeypatch.setattr(api_main, "get_turn_service", lambda: ts)
    monkeypatch.setattr(api_main, "FILE_UPLOAD_MAX_BYTES", 1024)

    client = TestClient(api_main.app)
    ok = client.post(
        "/v1/sessions/api-files/files",
        files={"file": ("hello.txt", io.BytesIO(b"hi there"), "text/plain")},
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["name"] == "hello.txt"
    assert body["size"] == 8
    file_id = body["file_id"]

    listed = client.get("/v1/sessions/api-files/files")
    assert listed.status_code == 200
    assert listed.json()["files"][0]["file_id"] == file_id

    too_big = client.post(
        "/v1/sessions/api-files/files",
        files={"file": ("big.bin", io.BytesIO(b"x" * 1025), "application/octet-stream")},
    )
    assert too_big.status_code == 413

    empty = client.post(
        "/v1/sessions/api-files/files",
        files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert empty.status_code == 400

    missing = client.post(
        "/v1/sessions/nope/files",
        files={"file": ("a.txt", io.BytesIO(b"a"), "text/plain")},
    )
    assert missing.status_code == 404

    deleted = client.delete(f"/v1/sessions/api-files/files/{file_id}")
    assert deleted.status_code == 200
    assert deleted.json()["soft"] is True
    assert client.get("/v1/sessions/api-files/files").json()["files"] == []
