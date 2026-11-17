"""Session precision ledger tools — thin wrappers around ``SessionLedger``."""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.tools import tool

from harness.clients import get_ledger_repo
from harness.repos.ledger import LedgerEntry, SessionLedgerRepository
from harness.turn_scope import active_session_id


class SessionLedger:
    """Per-session precision ledger operations (JSON tool payloads).

    Storage is one OpenSearch doc ``ledger-<session_id>``. Not injected into
    context every turn — the agent opens it via ``ledger_get`` when needed.
    """

    def __init__(
        self,
        repo: SessionLedgerRepository | None = None,
        *,
        repo_factory: Callable[[], SessionLedgerRepository] | None = None,
    ) -> None:
        self._repo = repo
        self._repo_factory = repo_factory or get_ledger_repo

    @property
    def repo(self) -> SessionLedgerRepository:
        if self._repo is not None:
            return self._repo
        return self._repo_factory()

    def bind_repo(self, repo: SessionLedgerRepository | None) -> None:
        """Test/DI hook: pin a repo instance (``None`` → factory again)."""
        self._repo = repo

    @staticmethod
    def _session_id() -> str:
        return (active_session_id() or "").strip()

    @staticmethod
    def _render_entries(
        entries: dict[str, LedgerEntry], keys: list[str] | None = None
    ) -> list[dict[str, Any]]:
        selected = keys if keys is not None else sorted(entries.keys())
        items: list[dict[str, Any]] = []
        for key in selected:
            entry = entries.get(key)
            if entry is None:
                continue
            items.append({"key": key, **entry.model_dump()})
        return items

    def get(self, keys: str = "") -> str:
        session_id = self._session_id()
        if not session_id:
            return json.dumps(
                {"ok": False, "error": "NO_SESSION", "entries": []}
            )
        key_list = None
        raw_keys = (keys or "").strip()
        if raw_keys:
            key_list = [k.strip() for k in raw_keys.split(",") if k.strip()]
        try:
            doc = self.repo.get(session_id)
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {"ok": False, "error": str(exc), "entries": []}
            )
        payload = self._render_entries(doc.entries, key_list)
        return json.dumps(
            {
                "ok": True,
                "session_id": session_id,
                "count": len(payload),
                "entries": payload,
            },
            ensure_ascii=False,
        )

    def set(
        self,
        key: str,
        value: str,
        description: str,
        kind: str = "other",
        unit: str = "",
        note: str = "",
    ) -> str:
        session_id = self._session_id()
        if not session_id:
            return json.dumps({"ok": False, "error": "NO_SESSION"})
        try:
            entry = self.repo.set_entry(
                session_id,
                key=key,
                value=value,
                kind=kind,
                description=description,
                unit=unit,
                note=note,
                source_turn_id="",
            )
        except ValueError as exc:
            msg = str(exc)
            err = "LEDGER_FULL" if msg.startswith("LEDGER_FULL") else "BAD_ENTRY"
            return json.dumps({"ok": False, "error": err, "hint": msg})
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps(
            {
                "ok": True,
                "key": (key or "").strip(),
                "entry": entry.model_dump(),
            },
            ensure_ascii=False,
        )

    def unset(self, key: str) -> str:
        session_id = self._session_id()
        if not session_id:
            return json.dumps({"ok": False, "error": "NO_SESSION"})
        try:
            removed = self.repo.unset_entry(session_id, key)
        except ValueError as exc:
            return json.dumps(
                {"ok": False, "error": "BAD_KEY", "hint": str(exc)}
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"ok": False, "error": str(exc)})
        return json.dumps(
            {"ok": True, "key": (key or "").strip(), "removed": bool(removed)}
        )


# Process-wide instance used by the registered @tool wrappers.
ledger = SessionLedger()


@tool
def ledger_get(keys: str = "") -> str:
    """Open this session's precision ledger (on demand — not injected every turn).

    Use BEFORE decisions that need exact values & sensitive decisions: amounts, limits, approval rules,
    entity/company/person names, record ids, dates, field mappings the user stated
    only in conversation. Compaction summaries are NOT authoritative for these —
    the ledger is. USER.md/AGENT.md are cross-session standing notes; this ledger
    is per-session task ground truth.

    keys: optional comma-separated key names; empty = return all entries.
    """
    return ledger.get(keys)


@tool
def ledger_set(
    key: str,
    value: str,
    description: str,
    kind: str = "other",
    unit: str = "",
    note: str = "",
) -> str:
    """Write or update one precision fact in this session's ledger.

    Store values that must not drift across turns: money amounts, numeric limits,
    business rules, exact names, record/case ids, dates. Include a clear
    `description` of what the key means (required on create; optional on update
    to keep the existing description). Prefer short verbatim values — not essays.
    Do NOT put these only in chat or rely on context compaction to remember them.

    kind: amount | limit | rule | name | id | date | other
    unit: optional (EUR, %, days, …)
    """
    return ledger.set(
        key=key,
        value=value,
        description=description,
        kind=kind,
        unit=unit,
        note=note,
    )


@tool
def ledger_unset(key: str) -> str:
    """Remove one key from this session's precision ledger."""
    return ledger.unset(key)
