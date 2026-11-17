"""Session precision ledger repo + tools."""

from __future__ import annotations

import json

from harness.repos.ledger import (
    LEDGER_MAX_ENTRIES,
    InMemorySessionLedgerRepository,
    LedgerEntry,
)
from harness.tools import ledger as ledger_mod
from harness.tools.ledger import ledger_get, ledger_set, ledger_unset
from harness.turn_scope import bind_turn_scope, make_turn_scope


def test_ledger_set_get_unset_roundtrip():
    repo = InMemorySessionLedgerRepository()
    entry = repo.set_entry(
        "s1",
        key="approved_amount",
        value="12450.00",
        kind="amount",
        description="Total amount user approved for this write",
        unit="EUR",
        note="after tax discussion",
        source_turn_id="t_1",
    )
    assert isinstance(entry, LedgerEntry)
    assert entry.value == "12450.00"
    assert entry.description.startswith("Total amount")
    doc = repo.get("s1")
    assert "approved_amount" in doc.entries
    # update keeps description when omitted
    repo.set_entry(
        "s1",
        key="approved_amount",
        value="13000",
        kind="amount",
        description="",
        unit="EUR",
    )
    doc2 = repo.get("s1")
    assert doc2.entries["approved_amount"].value == "13000"
    assert "Total amount" in doc2.entries["approved_amount"].description
    assert repo.unset_entry("s1", "approved_amount") is True
    assert repo.get("s1").entries == {}


def test_ledger_requires_description_on_create():
    repo = InMemorySessionLedgerRepository()
    try:
        repo.set_entry(
            "s1",
            key="x",
            value="1",
            kind="id",
            description="",
        )
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "description" in str(exc).lower()


def test_ledger_full_cap():
    repo = InMemorySessionLedgerRepository()
    for i in range(LEDGER_MAX_ENTRIES):
        repo.set_entry(
            "s1",
            key=f"k{i}",
            value=str(i),
            kind="other",
            description=f"desc {i}",
        )
    try:
        repo.set_entry(
            "s1",
            key="overflow",
            value="x",
            kind="other",
            description="too many",
        )
        assert False, "expected LEDGER_FULL"
    except ValueError as exc:
        assert "LEDGER_FULL" in str(exc)


def test_ledger_tools_roundtrip(monkeypatch):
    repo = InMemorySessionLedgerRepository()
    ledger_mod.ledger.bind_repo(repo)
    try:
        scope = make_turn_scope(session_id="tool-s", user_id="u")
        with bind_turn_scope(scope):
            out = ledger_set.invoke(
                {
                    "key": "cost_center",
                    "value": "CC-4401",
                    "description": "Cost center for leave request",
                    "kind": "id",
                }
            )
            data = json.loads(out)
            assert data["ok"] is True
            assert data["entry"]["value"] == "CC-4401"
            got = json.loads(ledger_get.invoke({"keys": ""}))
            assert got["ok"] is True
            assert got["count"] == 1
            assert got["entries"][0]["key"] == "cost_center"
            assert "ledger" in (ledger_get.description or "").lower()
            assert "compaction" in (ledger_get.description or "").lower()
            unset = json.loads(ledger_unset.invoke({"key": "cost_center"}))
            assert unset["removed"] is True
    finally:
        ledger_mod.ledger.bind_repo(None)
