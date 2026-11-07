"""OpenSearch session memory: append-only revisions, latest read."""

from __future__ import annotations

from typing import Any

import pytest

from harness.config import Settings, reset_settings
from harness.repos.memory import OpenSearchSessionMemoryRepository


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
        self.docs: list[dict[str, Any]] = []

    def index(self, *, index: str, id: str, body: dict[str, Any], refresh: bool = False) -> None:
        self.docs.append({"index": index, "id": id, "body": dict(body)})

    def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        filters = body["query"]["bool"]["filter"]
        want: dict[str, str] = {}
        for f in filters:
            term = f["term"]
            want.update(term)
        matches = [
            d["body"]
            for d in self.docs
            if d["index"] == index
            and all(str(d["body"].get(k)) == str(v) for k, v in want.items())
        ]
        matches.sort(
            key=lambda s: (int(s.get("revision") or 0), str(s.get("updated_at") or "")),
            reverse=True,
        )
        size = int(body.get("size") or 1)
        hits = [{"_source": m} for m in matches[:size]]
        return {"hits": {"hits": hits}}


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
    def test_user_append_only_latest(self, memory_repo):
        repo, client = memory_repo
        assert repo.read("s1", "user", user_id="u1") == ""

        repo.write("s1", "user", "# v1\nhello", user_id="u1")
        repo.write("s1", "user", "# v2\nworld", user_id="u1")

        assert len(client.docs) == 2
        assert client.docs[0]["body"]["revision"] == 1
        assert client.docs[1]["body"]["revision"] == 2
        assert client.docs[0]["id"] != client.docs[1]["id"]
        assert repo.read("s1", "user", user_id="u1") == "# v2\nworld"
        # Different user isolated
        assert repo.read("s1", "user", user_id="u2") == ""

    def test_agent_keyed_by_session(self, memory_repo):
        repo, _client = memory_repo
        repo.write("sess-a", "agent", "note A", user_id="u1")
        repo.write("sess-b", "agent", "note B", user_id="u1")
        assert repo.read("sess-a", "agent", user_id="u1") == "note A"
        assert repo.read("sess-b", "agent", user_id="u1") == "note B"

    def test_rejects_bad_target(self, memory_repo):
        repo, _ = memory_repo
        with pytest.raises(ValueError):
            repo.write("s", "nope", "x", user_id="u")

    def test_ensure_ready_creates_index(self, memory_repo):
        repo, client = memory_repo
        repo.ensure_ready()
        assert client.indices.created is not None
        assert client.indices.created["index"] == "test_session_memory"
