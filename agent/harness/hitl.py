"""HITL: MCP tool classification, confirmation gate, pause payloads."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from harness.enums import ApprovalMode


class ToolCategory(StrEnum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    UNKNOWN = "unknown"


class ConfirmationRequired(Exception):
    """Non-read MCP tool under approval_mode=confirm — do not call MCP yet."""

    def __init__(self, pending: PendingConfirmation) -> None:
        self.pending = pending
        super().__init__(
            f"Confirmation required for {pending.server}/{pending.tool_name} "
            f"({pending.category})"
        )


@dataclass
class PendingConfirmation:
    confirmation_id: str
    server: str
    tool_name: str
    arguments: dict[str, Any]
    category: ToolCategory
    call_id: str = ""
    tool_call_id: str = ""

    @classmethod
    def create(
        cls,
        *,
        server: str,
        tool_name: str,
        arguments: dict[str, Any],
        category: ToolCategory,
        call_id: str = "",
        tool_call_id: str = "",
        confirmation_id: str | None = None,
    ) -> PendingConfirmation:
        return cls(
            confirmation_id=confirmation_id or str(uuid.uuid4()),
            server=server,
            tool_name=tool_name,
            arguments=dict(arguments or {}),
            category=category,
            call_id=call_id or "",
            tool_call_id=tool_call_id or "",
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = str(self.category)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> PendingConfirmation | None:
        if not raw or not isinstance(raw, dict):
            return None
        cat = normalize_tool_category(raw.get("category"))
        return cls(
            confirmation_id=str(raw.get("confirmation_id") or ""),
            server=str(raw.get("server") or ""),
            tool_name=str(raw.get("tool_name") or ""),
            arguments=dict(raw.get("arguments") or {}),
            category=cat,
            call_id=str(raw.get("call_id") or ""),
            tool_call_id=str(raw.get("tool_call_id") or ""),
        )


@dataclass
class ResumeClaim:
    """Create-only claim that a confirmation_id resume was taken."""

    confirmation_id: str
    session_id: str
    created_at: str

    @classmethod
    def create(
        cls,
        *,
        confirmation_id: str,
        session_id: str,
        created_at: str | None = None,
    ) -> ResumeClaim:
        from datetime import datetime, timezone

        return cls(
            confirmation_id=(confirmation_id or "").strip(),
            session_id=(session_id or "").strip(),
            created_at=created_at
            or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ResumeClaim | None:
        if not raw or not isinstance(raw, dict):
            return None
        cid = str(raw.get("confirmation_id") or "").strip()
        if not cid:
            return None
        return cls(
            confirmation_id=cid,
            session_id=str(raw.get("session_id") or "").strip(),
            created_at=str(raw.get("created_at") or "").strip(),
        )

    def age_seconds(self, *, now: Any = None) -> float | None:
        from datetime import datetime, timezone

        raw = (self.created_at or "").strip()
        if not raw:
            return None
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        return max(0.0, (current - parsed).total_seconds())

    def is_expired(self, ttl_seconds: float, *, now: Any = None) -> bool:
        age = self.age_seconds(now=now)
        if age is None:
            return False
        return age >= float(ttl_seconds)

    @staticmethod
    def timed_out_tool_payload(*, reason: str = "") -> str:
        import json

        msg = (reason or "").strip() or (
            "This action timed out and may or may not have completed. "
            "Please verify in the product before trying again."
        )
        return json.dumps(
            {
                "ok": False,
                "error": "TIMED_OUT",
                "message": msg,
            }
        )


def normalize_tool_category(value: Any) -> ToolCategory:
    raw = str(value or "").strip().lower()
    for cat in ToolCategory:
        if raw == cat.value:
            return cat
    # common aliases
    if raw in ("readonly", "read_only", "get_", "list_", "fetch_", "query_"):
        return ToolCategory.READ
    if raw in ("delete", "destroy", "danger"):
        return ToolCategory.DESTRUCTIVE
    if raw in ("mutate", "update", "create", "post", "put", "patch"):
        return ToolCategory.WRITE
    return ToolCategory.UNKNOWN


def category_from_tool_descriptor(tool: dict[str, Any]) -> ToolCategory:
    """Prefer _meta.dentalpin.category, then annotations, else UNKNOWN (fail closed)."""
    meta_raw = tool.get("_meta")
    meta: dict[str, Any] = meta_raw if isinstance(meta_raw, dict) else {}
    dental_raw = meta.get("dentalpin")
    dental: dict[str, Any] = dental_raw if isinstance(dental_raw, dict) else {}
    if dental.get("category") is not None:
        return normalize_tool_category(dental.get("category"))
    annotations = tool.get("annotations")
    if isinstance(annotations, dict):
        if annotations.get("readOnlyHint") is True:
            return ToolCategory.READ
        if annotations.get("destructiveHint") is True:
            return ToolCategory.DESTRUCTIVE
        if "category" in annotations:
            return normalize_tool_category(annotations.get("category"))
    # title / name heuristics — still UNKNOWN preferred for fail-closed;
    # only treat explicit read hints above as read.
    return ToolCategory.UNKNOWN


def needs_confirmation(
    category: ToolCategory,
    approval_mode: ApprovalMode | str,
) -> bool:
    mode = (
        approval_mode
        if isinstance(approval_mode, ApprovalMode)
        else ApprovalMode.AUTO
        if str(approval_mode).strip().lower() == ApprovalMode.AUTO
        else ApprovalMode.CONFIRM
    )
    if mode is ApprovalMode.AUTO:
        return False
    return category is not ToolCategory.READ
