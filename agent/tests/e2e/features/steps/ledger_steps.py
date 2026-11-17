from __future__ import annotations

import json

from behave import given, then, when


def _ledger_payload(context, key: str = "", *, session_id: str | None = None) -> dict:
    sid = session_id or context.session_id
    out = context.api.call_tool(
        "ledger_get",
        {"keys": key},
        session_id=sid,
        user_id=getattr(context, "user_id", "") or "",
    )
    raw = out.get("output") or "{}"
    try:
        return json.loads(raw) if isinstance(raw, str) else dict(raw)
    except json.JSONDecodeError:
        return {"ok": False, "raw": raw}


def _entries_by_key(payload: dict) -> dict[str, dict]:
    items = payload.get("entries") or []
    out: dict[str, dict] = {}
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("key"):
                out[str(item["key"])] = item
    elif isinstance(items, dict):
        for k, v in items.items():
            out[str(k)] = v if isinstance(v, dict) else {"value": v}
    return out


@when(
    'I store ledger key "{key}" with value "{value}" and description "{description}"'
)
@given(
    'I store ledger key "{key}" with value "{value}" and description "{description}"'
)
def step_ledger_set(context, key: str, value: str, description: str):
    out = context.api.call_tool(
        "ledger_set",
        {
            "key": key,
            "value": value,
            "kind": "other",
            "description": description,
        },
        session_id=context.session_id,
        user_id=getattr(context, "user_id", "") or "",
    )
    context.last_tool = out
    raw = out.get("output") or ""
    try:
        body = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        body = {}
    assert body.get("ok") is True, out


@when('I unset ledger key "{key}"')
def step_ledger_unset(context, key: str):
    out = context.api.call_tool(
        "ledger_unset",
        {"key": key},
        session_id=context.session_id,
        user_id=getattr(context, "user_id", "") or "",
    )
    context.last_tool = out


@then('ledger key "{key}" still has value "{value}"')
def step_ledger_has(context, key: str, value: str):
    payload = _ledger_payload(context, key)
    assert payload.get("ok") is True, payload
    entries = _entries_by_key(payload)
    assert key in entries, payload
    assert str(entries[key].get("value")) == value, payload


@then('ledger key "{key}" is absent')
def step_ledger_absent(context, key: str):
    payload = _ledger_payload(context, key)
    entries = _entries_by_key(payload)
    assert key not in entries, payload


@then('ledger key "{key}" is absent in the second session')
def step_ledger_absent_second(context, key: str):
    sid = getattr(context, "second_session_id", None) or context.session_id
    payload = _ledger_payload(context, key, session_id=sid)
    entries = _entries_by_key(payload)
    assert key not in entries, payload
