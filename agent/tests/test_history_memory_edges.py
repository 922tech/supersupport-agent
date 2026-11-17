"""Edge coverage for history pagination/visibility, memory API, and turn cap."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from harness.config import reset_settings
from harness.config import MAX_VISIBLE_MESSAGES
from harness.turn import TurnService, get_turn_service


@pytest.fixture
def api_client(turn_service: TurnService, harness_session, monkeypatch, mcp_keypair):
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
        yield client, turn_service, harness_session


def _seed_visible(history, session_id: str, n: int, *, user_id: str = "u1") -> None:
    """Seed n visible user/assistant messages (alternating)."""
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        history.append(
            session_id,
            role,
            f"{role}-{i}",
            turn_index=i,
            user_id=user_id,
        )


def _seed_mixed(history, session_id: str, *, user_id: str = "u1") -> None:
    """Visible + tool + tool-call assistant rows."""
    history.append(session_id, "user", "hello", turn_index=0, user_id=user_id)
    history.append(
        session_id,
        "assistant",
        "",
        turn_index=1,
        user_id=user_id,
        tool_calls_json=json.dumps(
            [{"id": "c1", "name": "memory_read", "args": {}, "type": "tool_call"}]
        ),
    )
    history.append(
        session_id,
        "tool",
        '{"ok":true}',
        turn_index=2,
        user_id=user_id,
        tool_name="memory_read",
        tool_call_id="c1",
    )
    history.append(
        session_id, "assistant", "final answer", turn_index=3, user_id=user_id
    )


class TestHistoryApiEdges:
    def test_pagination_limit_offset_total(self, api_client):
        client, _ts, session = api_client
        sid = "hist-page-1"
        _seed_visible(session.history, sid, 10, user_id="u-page")

        r = client.get(f"/v1/sessions/{sid}/history", params={"limit": 3, "offset": 2})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total"] == 10
        assert body["limit"] == 3
        assert body["offset"] == 2
        assert [m["content"] for m in body["messages"]] == [
            "user-2",
            "assistant-3",
            "user-4",
        ]

    def test_history_hides_tools_and_tool_call_assistants(self, api_client):
        client, _ts, session = api_client
        sid = "hist-visible-1"
        _seed_mixed(session.history, sid, user_id="u-vis")

        r = client.get(f"/v1/sessions/{sid}/history")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["total"] == 2
        assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
        assert [m["content"] for m in body["messages"]] == ["hello", "final answer"]

    def test_search_skips_tool_rows(self, api_client):
        client, _ts, session = api_client
        sid = "hist-search-1"
        _seed_mixed(session.history, sid, user_id="u-search")
        # Also put the word into a tool body so a naive search would hit it.
        session.history.append(
            sid,
            "tool",
            "secret-token-in-tool",
            turn_index=4,
            user_id="u-search",
            tool_name="x",
            tool_call_id="c2",
        )
        session.history.append(
            sid,
            "assistant",
            "secret-token-in-reply",
            turn_index=5,
            user_id="u-search",
        )

        r = client.get(
            f"/v1/sessions/{sid}/history/search",
            params={"q": "secret-token", "top_k": 10},
        )
        assert r.status_code == 200, r.text
        hits = r.json()["hits"]
        assert len(hits) == 1
        assert hits[0]["content"] == "secret-token-in-reply"
        assert hits[0]["role"] == "assistant"

    def test_search_requires_query(self, api_client):
        client, _ts, _session = api_client
        r = client.get("/v1/sessions/s1/history/search")
        assert r.status_code == 422

    def test_append_stores_user_id(self, api_client):
        _client, _ts, session = api_client
        msg = session.history.append(
            "hist-uid-1", "user", "hi", user_id="owner-9", turn_index=0
        )
        assert msg.user_id == "owner-9"
        listed, total = session.history.list_session("hist-uid-1")
        assert total == 1
        assert listed[0].user_id == "owner-9"


class TestMemoryApiEdges:
    def test_upsert_and_fetch_user_memory(self, api_client):
        client, _ts, _session = api_client
        put = client.put(
            "/v1/memory",
            json={
                "target": "user",
                "user_id": "mem-u1",
                "content": "# profile\nlikes cats",
            },
        )
        assert put.status_code == 200, put.text
        assert put.json()["content"] == "# profile\nlikes cats"
        assert put.json()["target"] == "user"

        got = client.get(
            "/v1/memory", params={"target": "user", "user_id": "mem-u1"}
        )
        assert got.status_code == 200
        assert got.json()["content"] == "# profile\nlikes cats"

        # overwrite
        put2 = client.put(
            "/v1/memory",
            json={"target": "user", "user_id": "mem-u1", "content": "v2"},
        )
        assert put2.status_code == 200
        assert put2.json()["content"] == "v2"

    def test_upsert_and_fetch_agent_memory(self, api_client):
        client, _ts, _session = api_client
        put = client.put(
            "/v1/memory",
            json={
                "target": "agent",
                "user_id": "mem-u-agent",
                "session_id": "mem-sess-1",
                "content": "working on ticket",
            },
        )
        assert put.status_code == 200, put.text
        got = client.get(
            "/v1/memory",
            params={"target": "agent", "user_id": "mem-u-agent"},
        )
        assert got.status_code == 200
        assert got.json()["content"] == "working on ticket"
        # Cross-session: same user, different session id still reads the note
        got2 = client.get(
            "/v1/memory",
            params={"target": "agent", "user_id": "mem-u-agent", "session_id": "other"},
        )
        assert got2.json()["content"] == "working on ticket"

    def test_user_upsert_requires_user_id(self, api_client):
        client, _ts, _session = api_client
        r = client.put(
            "/v1/memory",
            json={"target": "user", "content": "x"},
        )
        assert r.status_code == 400
        assert "user_id" in r.json()["detail"]

    def test_agent_upsert_requires_user_id(self, api_client):
        client, _ts, _session = api_client
        r = client.put(
            "/v1/memory",
            json={"target": "agent", "content": "x"},
        )
        assert r.status_code == 400
        assert "user_id" in r.json()["detail"]

    def test_users_are_isolated(self, api_client):
        client, _ts, _session = api_client
        client.put(
            "/v1/memory",
            json={"target": "user", "user_id": "a", "content": "for-a"},
        )
        client.put(
            "/v1/memory",
            json={"target": "user", "user_id": "b", "content": "for-b"},
        )
        assert (
            client.get("/v1/memory", params={"target": "user", "user_id": "a"}).json()[
                "content"
            ]
            == "for-a"
        )
        assert (
            client.get("/v1/memory", params={"target": "user", "user_id": "b"}).json()[
                "content"
            ]
            == "for-b"
        )


class TestTurnVisibleCap:
    def test_rejects_turn_when_visible_history_full(self, api_client):
        client, turn_service, session = api_client
        sid = "cap-full-1"
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        _seed_visible(session.history, sid, MAX_VISIBLE_MESSAGES, user_id="cap-u")

        r = client.post(
            "/v1/turn",
            json={"text": "one more", "session_id": sid, "user_id": "cap-u"},
        )
        assert r.status_code == 400, r.text
        assert "history full" in r.json()["detail"]

    def test_allows_turn_just_under_cap(self, api_client):
        client, turn_service, session = api_client
        sid = "cap-ok-1"
        turn_service._graph.set_complete()  # type: ignore[attr-defined]
        _seed_visible(session.history, sid, MAX_VISIBLE_MESSAGES - 1, user_id="cap-u")

        r = client.post(
            "/v1/turn",
            json={"text": "still ok", "session_id": sid, "user_id": "cap-u"},
        )
        assert r.status_code == 200, r.text
        assert r.json()["reply"] == "Hello from harness."
