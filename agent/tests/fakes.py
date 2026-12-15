"""In-memory repos for harness tests (no OpenSearch / mem0)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from harness.repos.checkpoint import CheckpointRepository
from harness.repos.history import HistoryMessage, HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository
from harness.session import (
    SessionConfig,
    SessionExistsError,
    normalize_mcp_servers,
    normalize_session_id,
)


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
        user_id: str = "",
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
            user_id=(user_id or "").strip(),
            tool_name=tool_name or "",
            tool_call_id=tool_call_id or "",
            tool_calls_json=tool_calls_json or "",
        )
        self._rows.setdefault(sid, []).append(msg)
        self._turn[sid] = max(self._turn.get(sid, 0), idx + 1)
        return msg

    def list_session(
        self,
        session_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
        visible_only: bool = False,
        latest: bool = False,
    ) -> tuple[list[HistoryMessage], int]:
        all_msgs = list(self._rows.get((session_id or "").strip(), []))
        all_msgs.sort(key=lambda m: m.turn_index)
        if visible_only:
            all_msgs = [
                m
                for m in all_msgs
                if m.role in ("user", "assistant") and not m.tool_calls_json
            ]
        size = max(1, min(int(limit), 500))
        total = len(all_msgs)
        if latest:
            page = all_msgs[-size:] if size < total else list(all_msgs)
            return page, total
        frm = max(0, int(offset))
        return all_msgs[frm : frm + size], total

    def get_by_id(self, session_id: str, turn_id: str) -> HistoryMessage | None:
        sid = (session_id or "").strip()
        tid = (turn_id or "").strip()
        for m in self._rows.get(sid, []):
            if m.turn_id == tid:
                return m
        return None

    def search_session(
        self,
        session_id: str,
        query: str,
        *,
        top_k: int = 5,
        visible_only: bool = False,
    ) -> list[tuple[HistoryMessage, float]]:
        q = (query or "").strip()
        sid = (session_id or "").strip()
        if q.lower().startswith("ref="):
            hit = self.get_by_id(sid, q.split("=", 1)[1].strip())
            if hit is None:
                return []
            if visible_only and not (
                hit.role in ("user", "assistant") and not hit.tool_calls_json
            ):
                return []
            return [(hit, 1.0)]
        ql = q.lower()
        rows = list(self._rows.get(sid, []))
        if visible_only:
            rows = [
                m
                for m in rows
                if m.role in ("user", "assistant") and not m.tool_calls_json
            ]
        hits = [
            (m, 1.0)
            for m in rows
            if ql and ql in (m.content or "").lower()
        ]
        return hits[:top_k]

    def delete_session(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        rows = self._rows.pop(sid, [])
        self._turn.pop(sid, None)
        return len(rows)


class InMemoryCheckpointRepository(CheckpointRepository):
    def __init__(self) -> None:
        self._docs: dict[str, list[dict[str, Any]]] = {}

    def ensure_ready(self) -> None:
        return

    def append(
        self, session_id: str, snapshot: dict[str, Any], *, refresh: bool = False
    ) -> str:
        _ = refresh  # in-memory is immediately searchable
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

    def get_latest_for_confirmation(
        self, session_id: str, confirmation_id: str
    ) -> dict[str, Any] | None:
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        if not sid or not cid:
            return None
        rows = self._docs.get(sid) or []
        for doc in reversed(rows):
            if str(doc.get("confirmation_id") or "") == cid:
                return dict(doc)
        return None

    def delete_session(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        rows = self._docs.pop(sid, [])
        return len(rows)


class LaggyCheckpointRepository(InMemoryCheckpointRepository):
    """Simulates OpenSearch refresh=False: docs invisible to search until refresh.

    ``append(..., refresh=False)`` stores in a pending buffer.
    ``append(..., refresh=True)`` commits pending + the new doc to searchable store.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pending: dict[str, list[dict[str, Any]]] = {}

    def delete_session(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        pending = self._pending.pop(sid, [])
        return super().delete_session(sid) + len(pending)

    def append(
        self, session_id: str, snapshot: dict[str, Any], *, refresh: bool = False
    ) -> str:
        sid = (session_id or "").strip()
        doc = dict(snapshot)
        cid = str(doc.get("checkpoint_id") or uuid.uuid4())
        doc["checkpoint_id"] = cid
        doc["session_id"] = sid
        self._pending.setdefault(sid, []).append(doc)
        if refresh:
            self._flush(sid)
        return cid

    def _flush(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        pending = self._pending.pop(sid, [])
        if pending:
            self._docs.setdefault(sid, []).extend(pending)

    def flush_all(self) -> None:
        for sid in list(self._pending):
            self._flush(sid)

class InMemoryResumeClaimRepository:
    """Test double for ResumeClaimRepository (+ turn idempotency docs)."""

    def __init__(self) -> None:
        self._claims: dict[str, dict[str, Any]] = {}

    def ensure_ready(self) -> None:
        return

    def try_claim(self, claim: Any) -> bool:
        from harness.hitl import ResumeClaim

        if isinstance(claim, ResumeClaim):
            body = claim.to_dict()
            cid = claim.confirmation_id
        else:
            body = dict(claim or {})
            cid = str(body.get("confirmation_id") or "").strip()
        if not cid:
            raise ValueError("confirmation_id required for resume claim")
        if cid in self._claims:
            return False
        self._claims[cid] = body
        return True

    def get(self, confirmation_id: str) -> Any | None:
        from harness.hitl import ResumeClaim

        raw = self._claims.get((confirmation_id or "").strip())
        return ResumeClaim.from_dict(raw) if raw else None

    def try_create_doc(self, doc_id: str, body: dict[str, Any]) -> bool:
        did = (doc_id or "").strip()
        if not did:
            raise ValueError("doc_id required")
        if did in self._claims:
            return False
        self._claims[did] = dict(body or {})
        return True

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        raw = self._claims.get((doc_id or "").strip())
        return dict(raw) if raw is not None else None

    def put_doc(
        self, doc_id: str, body: dict[str, Any], *, refresh: bool = False
    ) -> None:
        _ = refresh
        did = (doc_id or "").strip()
        if not did:
            raise ValueError("doc_id required")
        self._claims[did] = dict(body or {})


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
        self._store: dict[tuple[str, str], str] = {}

    @staticmethod
    def _key(session_id: str, target: str, user_id: str) -> tuple[str, str]:
        _ = session_id
        t = (target or "").strip().lower()
        uid = (user_id or "").strip()
        if not uid:
            raise ValueError(f"user_id required for {t or 'memory'}")
        if t == "user":
            return ("user", uid)
        return ("agent", uid)

    def read(self, session_id: str, target: str, *, user_id: str = "") -> str:
        return self._store.get(self._key(session_id, target, user_id), "")

    def write(
        self, session_id: str, target: str, content: str, *, user_id: str = ""
    ) -> None:
        self._store[self._key(session_id, target, user_id)] = content or ""


class InMemorySessionConfigRepository:
    """Test double for SessionConfigRepository."""

    def __init__(self) -> None:
        self._latest: dict[str, dict[str, Any]] = {}

    def ensure_ready(self) -> None:
        return

    def get(self, session_id: str) -> SessionConfig | None:
        sid = normalize_session_id(session_id)
        raw = self._latest.get(sid)
        return SessionConfig.from_dict(raw) if raw else None

    def create(
        self,
        *,
        session_id: str,
        system_prompt: str,
        mcp_servers: dict[str, str] | None = None,
        bound_mcp_tools: dict[str, list[str]] | None = None,
        max_messages: int = 100,
        memory_enabled: bool = True,
        ltm_enabled: bool = True,
        compress_prompt: str = "",
        compress=None,
        middle_n: int = 0,
        context_window_budget: int = 0,
        mid_turn_checkpoint_every_n: int = 3,
        mid_turn_checkpoint_min_interval_s: float = 60.0,
        bridges=None,
        hooks_enabled: bool = True,
        max_llm_calls: int = 0,
        overwrite: bool = False,
    ) -> SessionConfig:
        from harness.compress_templates import CompressTemplates, validate_compress_templates

        sid = normalize_session_id(session_id)
        if sid in self._latest and not overwrite:
            raise SessionExistsError(f"session already exists: {sid}")
        try:
            max_msg = int(max_messages)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_messages must be an integer") from exc
        if max_msg < 1:
            raise ValueError("max_messages must be >= 1")
        try:
            mid = int(middle_n or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("middle_n must be an integer") from exc
        if mid < 0:
            raise ValueError("middle_n must be >= 0")
        try:
            cwb = int(context_window_budget or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("context_window_budget must be an integer") from exc
        if cwb < 0:
            raise ValueError("context_window_budget must be >= 0")
        try:
            every_n = int(mid_turn_checkpoint_every_n)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "mid_turn_checkpoint_every_n must be an integer"
            ) from exc
        if every_n < 0:
            raise ValueError("mid_turn_checkpoint_every_n must be >= 0")
        try:
            min_interval = float(mid_turn_checkpoint_min_interval_s)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "mid_turn_checkpoint_min_interval_s must be a number"
            ) from exc
        if min_interval < 0:
            raise ValueError("mid_turn_checkpoint_min_interval_s must be >= 0")
        if isinstance(compress, CompressTemplates):
            templates = compress
        else:
            templates = CompressTemplates.from_dict(
                compress if isinstance(compress, dict) else {}
            )
        validate_compress_templates(templates)
        from harness.bridge import BridgesConfig

        _bridges = BridgesConfig.from_mapping(bridges)
        try:
            _max_llm_calls = int(max_llm_calls or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_llm_calls must be an integer") from exc
        if _max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0")
        _hooks_enabled = bool(hooks_enabled)
        from harness.turn_scope import (
            bound_mcp_tools_as_jsonable,
            normalize_bound_mcp_tools,
        )

        _bound = bound_mcp_tools_as_jsonable(
            normalize_bound_mcp_tools(bound_mcp_tools)
        )
        cfg = SessionConfig(
            session_id=sid,
            system_prompt=(system_prompt or "").strip(),
            mcp_servers=normalize_mcp_servers(mcp_servers),
            bound_mcp_tools=_bound,
            max_messages=max_msg,
            memory_enabled=bool(memory_enabled),
            ltm_enabled=bool(ltm_enabled),
            compress_prompt=(compress_prompt or "").strip(),
            compress=templates,
            middle_n=mid,
            context_window_budget=cwb,
            mid_turn_checkpoint_every_n=every_n,
            mid_turn_checkpoint_min_interval_s=min_interval,
            bridges=_bridges,
            hooks_enabled=_hooks_enabled,
            max_llm_calls=_max_llm_calls,
        )
        if not cfg.system_prompt:
            raise ValueError("system_prompt is required")
        self._latest[sid] = cfg.to_dict()
        return cfg

    def delete(self, session_id: str) -> int:
        sid = normalize_session_id(session_id)
        if sid in self._latest:
            del self._latest[sid]
            return 1
        return 0
