"""Per-session precision ledger — OpenSearch document of key→entry maps."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Literal

from opensearchpy import OpenSearch
from pydantic import BaseModel, Field, field_validator

from harness.config import (
    LEDGER_MAX_DESCRIPTION_CHARS,
    LEDGER_MAX_ENTRIES,
    LEDGER_MAX_NOTE_CHARS,
    LEDGER_MAX_VALUE_CHARS,
    Settings,
    get_settings,
)

logger = logging.getLogger(__name__)

LedgerKind = Literal["amount", "limit", "rule", "name", "id", "date", "other"]
VALID_KINDS: frozenset[str] = frozenset(
    {"amount", "limit", "rule", "name", "id", "date", "other"}
)


class LedgerEntry(BaseModel):
    """One precision fact stored under a ledger key."""

    value: str
    kind: LedgerKind = "other"
    description: str = ""
    unit: str = ""
    note: str = ""
    source_turn_id: str = ""
    updated_at: str = ""

    @field_validator("value", "description", "unit", "note", "source_turn_id", mode="before")
    @classmethod
    def _strip_str(cls, v: Any) -> str:
        return "" if v is None else str(v).strip()

    @field_validator("kind", mode="before")
    @classmethod
    def _normalize_kind(cls, v: Any) -> str:
        return normalize_kind(str(v or ""))


class LedgerDocument(BaseModel):
    """Full per-session ledger document (``ledger-<session_id>``)."""

    session_id: str
    doc_type: Literal["ledger"] = "ledger"
    updated_at: str = ""
    entries: dict[str, LedgerEntry] = Field(default_factory=dict)


class SessionLedgerRepository(ABC):
    def ensure_ready(self) -> None:
        """Optional index / schema warmup."""

    @abstractmethod
    def get(self, session_id: str) -> LedgerDocument:
        """Return ledger document (may have empty entries)."""

    @abstractmethod
    def set_entry(
        self,
        session_id: str,
        *,
        key: str,
        value: str,
        kind: str,
        description: str,
        unit: str = "",
        note: str = "",
        source_turn_id: str = "",
    ) -> LedgerEntry:
        """Upsert one entry; returns the written entry."""

    @abstractmethod
    def unset_entry(self, session_id: str, key: str) -> bool:
        """Remove key if present. True when something was removed."""


def normalize_key(key: str) -> str:
    k = (key or "").strip()
    if not k:
        raise ValueError("key required")
    if len(k) > 80:
        raise ValueError("key too long (max 80)")
    return k


def normalize_kind(kind: str) -> str:
    k = (kind or "").strip().lower() or "other"
    if k not in VALID_KINDS:
        raise ValueError(
            f"kind must be one of: {', '.join(sorted(VALID_KINDS))}"
        )
    return k


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def empty_ledger(session_id: str) -> LedgerDocument:
    return LedgerDocument(
        session_id=(session_id or "").strip(),
        updated_at=_now(),
        entries={},
    )


def build_entry(
    *,
    value: str,
    kind: str,
    description: str,
    unit: str = "",
    note: str = "",
    source_turn_id: str = "",
    existing: LedgerEntry | None = None,
) -> LedgerEntry:
    """Validate and assemble a ``LedgerEntry`` (create or update)."""
    val = (value or "").strip()
    if not val:
        raise ValueError("value required")
    if len(val) > LEDGER_MAX_VALUE_CHARS:
        raise ValueError(
            f"value too long (max {LEDGER_MAX_VALUE_CHARS} chars)"
        )
    desc = (description or "").strip()
    if not desc:
        if existing and existing.description.strip():
            desc = existing.description.strip()
        else:
            raise ValueError("description required when creating a key")
    if len(desc) > LEDGER_MAX_DESCRIPTION_CHARS:
        raise ValueError(
            f"description too long (max {LEDGER_MAX_DESCRIPTION_CHARS} chars)"
        )
    note_s = (note or "").strip()
    if len(note_s) > LEDGER_MAX_NOTE_CHARS:
        raise ValueError(
            f"note too long (max {LEDGER_MAX_NOTE_CHARS} chars)"
        )
    turn = (source_turn_id or "").strip()
    if not turn and existing is not None:
        turn = existing.source_turn_id
    return LedgerEntry(
        value=val,
        kind=normalize_kind(kind),  # type: ignore[arg-type]
        description=desc,
        unit=(unit or "").strip(),
        note=note_s,
        source_turn_id=turn,
        updated_at=_now(),
    )


def upsert_entry(
    doc: LedgerDocument,
    *,
    key: str,
    value: str,
    kind: str,
    description: str,
    unit: str = "",
    note: str = "",
    source_turn_id: str = "",
) -> tuple[LedgerDocument, LedgerEntry]:
    """Apply set_entry semantics onto a document; returns (new_doc, entry)."""
    k = normalize_key(key)
    existing = doc.entries.get(k)
    if existing is None and len(doc.entries) >= LEDGER_MAX_ENTRIES:
        raise ValueError(
            f"LEDGER_FULL: max {LEDGER_MAX_ENTRIES} keys; "
            "unset or replace an existing key"
        )
    entry = build_entry(
        value=value,
        kind=kind,
        description=description,
        unit=unit,
        note=note,
        source_turn_id=source_turn_id,
        existing=existing,
    )
    entries = dict(doc.entries)
    entries[k] = entry
    updated = doc.model_copy(
        update={"entries": entries, "updated_at": entry.updated_at}
    )
    return updated, entry


class OpenSearchSessionLedgerRepository(SessionLedgerRepository):
    """One document per session: ``ledger-<session_id>``."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenSearch | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            from harness.clients import get_opensearch_client

            self._client = get_opensearch_client()
        self._ready = False

    @property
    def index(self) -> str:
        return self._settings.opensearch_ledger_index

    @staticmethod
    def _doc_id(session_id: str) -> str:
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        return f"ledger-{sid}"

    def ensure_ready(self) -> None:
        if self._ready:
            return
        if not self._client.indices.exists(index=self.index):
            self._client.indices.create(index=self.index, body=self._index_body())
            logger.info("Created OpenSearch index %s", self.index)
        else:
            logger.info("OpenSearch index %s already exists", self.index)
        self._ready = True

    def _index_body(self) -> dict[str, Any]:
        return {
            "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
            "mappings": {
                "properties": {
                    "session_id": {"type": "keyword"},
                    "doc_type": {"type": "keyword"},
                    "updated_at": {"type": "date"},
                    "entries": {"type": "object", "enabled": True},
                }
            },
        }

    def _load(self, session_id: str) -> LedgerDocument:
        self.ensure_ready()
        doc_id = self._doc_id(session_id)
        try:
            res = self._client.get(index=self.index, id=doc_id)
        except Exception:  # noqa: BLE001
            return empty_ledger(session_id)
        if not res or not res.get("found", True):
            return empty_ledger(session_id)
        src = res.get("_source") or {}
        raw_entries = src.get("entries")
        entries: dict[str, LedgerEntry] = {}
        if isinstance(raw_entries, dict):
            for key, raw in raw_entries.items():
                if not isinstance(raw, dict):
                    continue
                try:
                    entries[str(key)] = LedgerEntry.model_validate(raw)
                except Exception:  # noqa: BLE001
                    logger.warning("skip invalid ledger entry key=%s", key)
        return LedgerDocument(
            session_id=(session_id or "").strip(),
            updated_at=str(src.get("updated_at") or _now()),
            entries=entries,
        )

    def _save(self, session_id: str, doc: LedgerDocument) -> None:
        self.ensure_ready()
        doc_id = self._doc_id(session_id)
        payload = {
            "session_id": (session_id or "").strip(),
            "doc_type": "ledger",
            "updated_at": _now(),
            "entries": {
                k: e.model_dump() for k, e in doc.entries.items()
            },
        }
        # Use index (full replace). update() merges nested `entries` and
        # would resurrect keys removed by unset_entry.
        self._client.index(
            index=self.index,
            id=doc_id,
            body=payload,
            params={"refresh": "true"},
        )

    def get(self, session_id: str) -> LedgerDocument:
        return self._load(session_id)

    def set_entry(
        self,
        session_id: str,
        *,
        key: str,
        value: str,
        kind: str,
        description: str,
        unit: str = "",
        note: str = "",
        source_turn_id: str = "",
    ) -> LedgerEntry:
        doc = self._load(session_id)
        updated, entry = upsert_entry(
            doc,
            key=key,
            value=value,
            kind=kind,
            description=description,
            unit=unit,
            note=note,
            source_turn_id=source_turn_id,
        )
        self._save(session_id, updated)
        return entry

    def unset_entry(self, session_id: str, key: str) -> bool:
        k = normalize_key(key)
        doc = self._load(session_id)
        if k not in doc.entries:
            return False
        entries = dict(doc.entries)
        del entries[k]
        self._save(
            session_id,
            doc.model_copy(update={"entries": entries, "updated_at": _now()}),
        )
        return True


class InMemorySessionLedgerRepository(SessionLedgerRepository):
    """Test double — same semantics as OpenSearch backend."""

    def __init__(self) -> None:
        self._store: dict[str, LedgerDocument] = {}

    def get(self, session_id: str) -> LedgerDocument:
        sid = (session_id or "").strip()
        doc = self._store.get(sid)
        if doc is None:
            return empty_ledger(sid)
        return doc.model_copy(deep=True)

    def set_entry(
        self,
        session_id: str,
        *,
        key: str,
        value: str,
        kind: str,
        description: str,
        unit: str = "",
        note: str = "",
        source_turn_id: str = "",
    ) -> LedgerEntry:
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        doc = self.get(sid)
        updated, entry = upsert_entry(
            doc,
            key=key,
            value=value,
            kind=kind,
            description=description,
            unit=unit,
            note=note,
            source_turn_id=source_turn_id,
        )
        self._store[sid] = updated
        return entry

    def unset_entry(self, session_id: str, key: str) -> bool:
        k = normalize_key(key)
        sid = (session_id or "").strip()
        doc = self._store.get(sid)
        if doc is None or k not in doc.entries:
            return False
        entries = dict(doc.entries)
        del entries[k]
        self._store[sid] = doc.model_copy(
            update={"entries": entries, "updated_at": _now()}
        )
        return True
