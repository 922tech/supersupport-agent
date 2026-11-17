"""OpenSearch session config: append-only create + get."""

from __future__ import annotations

from typing import Any

import pytest

from harness.config import reset_settings
from harness.repos.session_config import OpenSearchSessionConfigRepository
from harness.session import SessionExistsError

class _FakeIndices:
    def exists(self, index: str) -> bool:
        return False

    def create(self, index: str, body: dict[str, Any]) -> None:
        self.created = {"index": index, "body": body}


class _FakeOS:
    def __init__(self) -> None:
        self.indices = _FakeIndices()
        self.docs: list[dict[str, Any]] = []

    def index(
        self,
        *,
        index: str,
        id: str,
        body: dict[str, Any],
        params: dict[str, Any] | None = None,
        headers: Any = None,
    ) -> None:
        _ = headers
        self.docs.append(
            {
                "index": index,
                "id": id,
                "body": dict(body),
                "params": dict(params or {}),
            }
        )

    def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
        sid = body["query"]["term"]["session_id"]
        matches = [
            d["body"]
            for d in self.docs
            if d["index"] == index and d["body"].get("session_id") == sid
        ]
        matches.sort(
            key=lambda s: (int(s.get("revision") or 0), str(s.get("updated_at") or "")),
            reverse=True,
        )
        size = int(body.get("size") or 1)
        return {"hits": {"hits": [{"_source": m} for m in matches[:size]]}}


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENSEARCH_SESSION_INDEX", "test_sessions")
    reset_settings()
    from harness.config import get_settings

    client = _FakeOS()
    return OpenSearchSessionConfigRepository(
        settings=get_settings(), client=client  # type: ignore[arg-type]
    ), client


class TestOpenSearchSessionConfig:
    def test_create_get_and_duplicate(self, repo):
        r, client = repo
        cfg = r.create(
            session_id="sess-1",
            system_prompt="You are test.",
            mcp_servers={"intro-calls": "https://mcp.example/intro/mcp"},
        )
        assert cfg.session_id == "sess-1"
        assert cfg.mcp_servers["intro-calls"].endswith("/mcp")
        assert len(client.docs) == 1
        assert client.docs[0]["body"]["revision"] == 1

        got = r.get("sess-1")
        assert got is not None
        assert got.system_prompt == "You are test."
        assert got.mcp_servers == cfg.mcp_servers

        with pytest.raises(SessionExistsError):
            r.create(
                session_id="sess-1",
                system_prompt="other",
                mcp_servers={},
            )

        # overwrite appends revision 2
        cfg2 = r.create(
            session_id="sess-1",
            system_prompt="Updated.",
            mcp_servers={},
            overwrite=True,
        )
        assert cfg2.system_prompt == "Updated."
        assert r.get("sess-1").system_prompt == "Updated."  # type: ignore[union-attr]
        assert client.docs[-1]["body"]["revision"] == 2

    def test_missing_returns_none(self, repo):
        r, _ = repo
        assert r.get("nope") is None
