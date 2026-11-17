"""OpenSearch session memory: upsert by stable doc id."""

from __future__ import annotations

from typing import Any

import pytest

from harness.config import Settings, reset_settings
from harness.repos.memory import (
    FileSessionMemoryRepository,
    OpenSearchSessionMemoryRepository,
)


class _FakeIndices:
    def __init__(self) -> None:
        self.exists_called = False
        self.created: dict[str, Any] | None = None

    def exists(self, index: str) -> bool:
        self.exists_called = True
        return False

    def create(self, index: str, body: dict[str, Any]) -> None:
        self.created = {"index": index, "body": body}


class _FakeOS:
    """Minimal OpenSearch stand-in for memory repo unit tests."""

    def __init__(self) -> None:
        self.indices = _FakeIndices()
        self.docs: dict[str, dict[str, Any]] = {}
        self.last_update: dict[str, Any] = {}

    def get(self, *, index: str, id: str) -> dict[str, Any]:
        key = f"{index}:{id}"
        if key not in self.docs:
            raise Exception("not_found")
        return {"_index": index, "id": id, "found": True, "_source": dict(self.docs[key])}

    def update(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        params: dict[str, Any] | None = None,
        headers: Any = None,
    ) -> dict[str, Any]:
        _ = headers
        p = dict(params or {})
        self.last_update = {
            "index": index,
            "id": id,
            "retry_on_conflict": int(p.get("retry_on_conflict") or 0),
            "refresh": p.get("refresh"),
            "doc_as_upsert": bool(body.get("doc_as_upsert")),
            "params": p,
        }
        key = f"{index}:{id}"
        doc = dict(body.get("doc") or {})
        if key in self.docs:
            self.docs[key].update(doc)
        elif body.get("doc_as_upsert"):
            self.docs[key] = doc
        else:
            raise Exception("not_found")
        return {"result": "updated"}


@pytest.fixture
def memory_settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("OPENSEARCH_MEMORY_INDEX", "test_session_memory")
    reset_settings()
    from harness.config import get_settings

    return get_settings()


@pytest.fixture
def memory_repo(memory_settings: Settings) -> tuple[OpenSearchSessionMemoryRepository, _FakeOS]:
    client = _FakeOS()
    repo = OpenSearchSessionMemoryRepository(settings=memory_settings, client=client)  # type: ignore[arg-type]
    return repo, client


class TestOpenSearchSessionMemory:
    def test_user_upsert_stable_id(self, memory_repo):
        repo, client = memory_repo
        assert repo.read("s1", "user", user_id="u1") == ""

        repo.write("s1", "user", "# v1\nhello", user_id="u1")
        repo.write("s1", "user", "# v2\nworld", user_id="u1")

        assert list(client.docs.keys()) == ["test_session_memory:user-u1"]
        assert repo.read("s1", "user", user_id="u1") == "# v2\nworld"
        # Different user isolated
        assert repo.read("s1", "user", user_id="u2") == ""


    def test_agent_keyed_by_user(self, memory_repo):
        repo, client = memory_repo
        repo.write("sess-a", "agent", "note A", user_id="u1")
        repo.write("sess-b", "agent", "note B", user_id="u1")
        # Same user → same AGENT.md across sessions (last write wins)
        assert repo.read("sess-a", "agent", user_id="u1") == "note B"
        assert repo.read("sess-b", "agent", user_id="u1") == "note B"
        assert list(client.docs.keys()) == ["test_session_memory:agent-u1"]
        repo.write("sess-c", "agent", "other", user_id="u2")
        assert repo.read("sess-a", "agent", user_id="u2") == "other"
        assert repo.read("sess-a", "agent", user_id="u1") == "note B"

    def test_rejects_bad_target(self, memory_repo):
        repo, _ = memory_repo
        with pytest.raises(ValueError):
            repo.write("s", "nope", "x", user_id="u")


    def test_update_uses_retry_on_conflict(self, memory_repo):
        repo, client = memory_repo
        repo.write("sess", "agent", "n1", user_id="u")
        assert client.last_update["id"] == "agent-u"
        assert client.last_update["retry_on_conflict"] == 3
        assert client.last_update["doc_as_upsert"] is True
        assert client.last_update["refresh"] == "true"

    def test_empty_user_id_rejected(self, memory_repo):
        repo, _ = memory_repo
        with pytest.raises(ValueError, match="user_id required"):
            repo.write("s", "user", "x", user_id="")

    def test_empty_user_id_read_returns_empty(self, memory_repo):
        repo, _ = memory_repo
        assert repo.read("s", "user", user_id="") == ""
        assert repo.read("s", "agent", user_id="") == ""

    def test_ensure_ready_creates_index(self, memory_repo):
        repo, client = memory_repo
        repo.ensure_ready()
        assert client.indices.created is not None
        assert client.indices.created["index"] == "test_session_memory"


class TestFileSessionMemory:
    @pytest.fixture
    def file_repo(self, memory_settings: Settings) -> FileSessionMemoryRepository:
        return FileSessionMemoryRepository(settings=memory_settings)

    def test_user_and_agent_roundtrip(self, file_repo: FileSessionMemoryRepository):
        file_repo.write("s1", "user", "# me", user_id="u1")
        file_repo.write("s1", "agent", "note", user_id="u1")
        assert file_repo.read("s1", "user", user_id="u1") == "# me"
        assert file_repo.read("s2", "agent", user_id="u1") == "note"  # cross-session
        assert file_repo.read("s1", "user", user_id="u2") == ""

    def test_empty_user_id_read_and_write(self, file_repo: FileSessionMemoryRepository):
        assert file_repo.read("s", "user", user_id="") == ""
        with pytest.raises(ValueError, match="user_id required"):
            file_repo.write("s", "user", "x", user_id="")

    def test_rejects_bad_target(self, file_repo: FileSessionMemoryRepository):
        with pytest.raises(ValueError):
            file_repo.write("s", "nope", "x", user_id="u")


class TestTurnScopeNoDefaultUser:
    def test_make_turn_scope_keeps_empty_user_id(self):
        from harness.turn_scope import active_user_id, bind_turn_scope, make_turn_scope

        scope = make_turn_scope(session_id="s", user_id="")
        assert scope.user_id == ""
        with bind_turn_scope(scope):
            assert active_user_id() == ""
