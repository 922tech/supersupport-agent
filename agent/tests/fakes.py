"""In-memory repos for harness tests (no OpenSearch / mem0)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from harness.repos.checkpoint import CheckpointRepository
from harness.repos.history import HistoryMessage, HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository


class InMemoryHistoryRepository(HistoryRepository):
    def __init__(self) -> None:
        self._rows: dict[str, list[HistoryMessage]] = {}
        self._turn: dict[str, int] = {}

    def ensure_ready(self) -> None:
        return

    def next_turn_index(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        return int(self._turn.get(sid, 0))

    def append(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        refresh: bool = False,
        tool_name: str = "",
        tool_call_id: str = "",
        tool_calls_json: str = "",
        turn_index: int | None = None,
    ) -> HistoryMessage:
        _ = refresh
        sid = (session_id or "").strip()
        idx = self.next_turn_index(sid) if turn_index is None else int(turn_index)
        msg = HistoryMessage(
            session_id=sid,
            turn_index=idx,
            role=role,
            content=content or "",
            turn_id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
            tool_name=tool_name or "",
            tool_call_id=tool_call_id or "",
            tool_calls_json=tool_calls_json or "",
        )
        self._rows.setdefault(sid, []).append(msg)
        self._turn[sid] = max(self._turn.get(sid, 0), idx + 1)
        return msg

    def list_session(self, session_id: str) -> list[HistoryMessage]:
        return list(self._rows.get((session_id or "").strip(), []))

    def get_by_id(self, session_id: str, turn_id: str) -> HistoryMessage | None:
        for m in self.list_session(session_id):
            if m.turn_id == turn_id:
                return m
        return None

    def search_session(
        self, session_id: str, query: str, *, top_k: int = 5
    ) -> list[tuple[HistoryMessage, float]]:
        q = (query or "").lower()
        hits = [
            (m, 1.0)
            for m in self.list_session(session_id)
            if q and q in (m.content or "").lower()
        ]
        return hits[: top_k]


class InMemoryCheckpointRepository(CheckpointRepository):
    def __init__(self) -> None:
        self._docs: dict[str, list[dict[str, Any]]] = {}

    def ensure_ready(self) -> None:
        return

    def append(self, session_id: str, snapshot: dict[str, Any]) -> str:
        sid = (session_id or "").strip()
        doc = dict(snapshot)
        cid = str(doc.get("checkpoint_id") or uuid.uuid4())
        doc["checkpoint_id"] = cid
        doc["session_id"] = sid
        self._docs.setdefault(sid, []).append(doc)
        return cid

    def get_latest(self, session_id: str) -> dict[str, Any] | None:
        rows = self._docs.get((session_id or "").strip()) or []
        return dict(rows[-1]) if rows else None


class NullLtmRepository(LongTermMemoryRepository):
    def ensure_ready(self) -> None:
        return

    def fetch(self, session_id: str, query: str, *, user_id: str = "") -> str:
        return ""

    def remember(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        *,
        user_id: str = "",
    ) -> None:
        return


class InMemorySessionMemory(SessionMemoryRepository):
    def __init__(self) -> None:
        self._store: dict[tuple[str, str, str], str] = {}

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        key = ((session_id or "").strip(), target, (user_id or "").strip())
        return self._store.get(key, "")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        key = ((session_id or "").strip(), target, (user_id or "").strip())
        self._store[key] = content or ""
