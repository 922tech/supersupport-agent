"""Turn idempotency helpers (claims live in the resume-claim OpenSearch index)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping


IDEMPOTENCY_KEY_MAX_LEN = 256
_CLAIM_PREFIX = "turn:"


class TurnInProgressError(Exception):
    """Same idempotency key is already running."""

    def __init__(self, session_id: str, key: str) -> None:
        self.session_id = session_id
        self.key = key
        super().__init__("turn_in_progress")


class IdempotencyConflictError(Exception):
    """Same key reused with a different request body."""

    def __init__(self, session_id: str, key: str) -> None:
        self.session_id = session_id
        self.key = key
        super().__init__("idempotency_conflict")


def normalize_idempotency_key(value: str | None) -> str | None:
    if value is None:
        return None
    key = str(value).strip()
    if not key:
        return None
    if len(key) > IDEMPOTENCY_KEY_MAX_LEN:
        raise ValueError(
            f"idempotency_key longer than {IDEMPOTENCY_KEY_MAX_LEN} characters"
        )
    if re.search(r"[\x00-\x1f]", key):
        raise ValueError("idempotency_key must not contain control characters")
    return key


def turn_claim_id(session_id: str, key: str) -> str:
    sid = (session_id or "").strip()
    k = normalize_idempotency_key(key)
    if not sid:
        raise ValueError("session_id required for turn idempotency claim")
    if not k:
        raise ValueError("idempotency_key required for turn idempotency claim")
    return f"{_CLAIM_PREFIX}{sid}:{k}"


def _stable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _stable(obj[k]) for k in sorted(obj, key=lambda x: str(x))}
    if isinstance(obj, (list, tuple)):
        return [_stable(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def request_hash(
    *,
    text: str,
    attachments: Any = None,
    mcp_tools: Any = None,
    bridges: Any = None,
    hooks_enabled: Any = None,
    max_llm_calls: Any = None,
    approval_mode: Any = None,
    locale: Any = None,
    interrupted: bool = False,
    user_id: str = "",
    system_prompt: str = "",
) -> str:
    """Hash durable turn inputs (never secrets / headers / llm.secret)."""
    payload = {
        "text": (text or "").strip(),
        "attachments": _stable(attachments),
        "mcp_tools": _stable(mcp_tools),
        "bridges": _stable(bridges),
        "hooks_enabled": hooks_enabled,
        "max_llm_calls": max_llm_calls,
        "approval_mode": (
            str(approval_mode) if approval_mode is not None else None
        ),
        "locale": locale,
        "interrupted": bool(interrupted),
        "user_id": (user_id or "").strip(),
        "system_prompt": (system_prompt or "").strip(),
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class TurnIdempotencyClaim:
    """Create-only turn claim stored under doc id ``turn:{session}:{key}``."""

    kind: str = "turn"
    session_id: str = ""
    idempotency_key: str = ""
    request_hash: str = ""
    status: str = "in_flight"  # in_flight | complete
    created_at: str = ""
    updated_at: str = ""
    response: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> TurnIdempotencyClaim | None:
        if not raw or not isinstance(raw, Mapping):
            return None
        key = str(raw.get("idempotency_key") or "").strip()
        sid = str(raw.get("session_id") or "").strip()
        if not key or not sid:
            return None
        status = str(raw.get("status") or "in_flight").strip() or "in_flight"
        resp = raw.get("response")
        return cls(
            kind=str(raw.get("kind") or "turn"),
            session_id=sid,
            idempotency_key=key,
            request_hash=str(raw.get("request_hash") or ""),
            status=status,
            created_at=str(raw.get("created_at") or ""),
            updated_at=str(raw.get("updated_at") or ""),
            response=dict(resp) if isinstance(resp, Mapping) else {},
        )

    @classmethod
    def begin(
        cls,
        *,
        session_id: str,
        key: str,
        request_hash: str,
    ) -> TurnIdempotencyClaim:
        now = _now_iso()
        return cls(
            session_id=(session_id or "").strip(),
            idempotency_key=normalize_idempotency_key(key) or "",
            request_hash=(request_hash or "").strip(),
            status="in_flight",
            created_at=now,
            updated_at=now,
            response={},
        )

    def age_seconds(self, *, now: datetime | None = None) -> float | None:
        raw = (self.created_at or "").strip()
        if not raw:
            return None
        try:
            ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        n = now or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return max(0.0, (n - ts).total_seconds())

    def is_expired(self, ttl_seconds: float, *, now: datetime | None = None) -> bool:
        age = self.age_seconds(now=now)
        if age is None:
            return False
        return age >= float(ttl_seconds)
