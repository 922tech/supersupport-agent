"""BDD steps for final-frame turn_id / usage / context-window metadata."""

from __future__ import annotations

from behave import then, when


def _final_event(events: list[dict]) -> dict:
    finals = [e for e in events if e.get("type") == "final"]
    assert finals, f"no final event in {events!r}"
    return finals[-1]


@when('I stream a plain turn "{text}"')
def step_stream_plain_turn(context, text: str):
    events = context.api.turn_stream(
        text,
        session_id=context.session_id,
        user_id=context.user_id,
    )
    context.last_events = events
    context.last_final = _final_event(events)
    context.last_turn_id = str(context.last_final.get("turn_id") or "")


@when('I send a plain turn "{text}"')
def step_send_plain_turn(context, text: str):
    body = context.api.turn(
        text,
        session_id=context.session_id,
        user_id=context.user_id,
        speak=False,
    )
    context.last_turn = body
    context.last_final = body
    context.last_turn_id = str(body.get("turn_id") or "")


@then("the stream final event has a non-empty turn_id")
def step_stream_turn_id(context):
    final = context.last_final
    assert final.get("type") == "final", final
    assert str(final.get("turn_id") or "").strip(), final


@then("the turn response has a non-empty turn_id")
def step_sync_turn_id(context):
    body = context.last_turn
    assert str(body.get("turn_id") or "").strip(), body


@then("the stream final event has context window fields")
@then("the turn response has context window fields")
def step_context_window_fields(context):
    body = context.last_final
    used = body.get("context_used")
    budget = body.get("context_budget")
    fill = body.get("fill")
    assert isinstance(used, int) and used > 0, body
    assert isinstance(budget, int) and budget > 0, body
    assert isinstance(fill, (int, float)), body
    expected = min(1.0, float(used) / float(budget))
    assert abs(float(fill) - expected) < 1e-6, (fill, expected, body)
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        assert key in body, body
        assert int(body.get(key) or 0) >= 0, body


@then("history contains the assistant row for that turn_id")
def step_history_has_turn_id(context):
    turn_id = str(context.last_turn_id or "").strip()
    assert turn_id, "missing turn_id"
    # Prefer realtime ref lookup (GET by id) — does not depend on refresh.
    searched = context.api.search_history(context.session_id, f"ref={turn_id}", top_k=1)
    hits = searched.get("hits") or []
    match = hits[0] if hits else None
    if match is None:
        hist = context.api.get_history(context.session_id)
        rows = hist.get("messages") or []
        match = next((m for m in rows if str(m.get("turn_id") or "") == turn_id), None)
    assert match is not None, {"turn_id": turn_id, "search": searched}
    assert match.get("role") == "assistant", match


@then("the stream final event includes gateway cost")
@then("the turn response includes gateway cost")
def step_gateway_cost(context):
    body = context.last_final
    assert body.get("cost") is not None, body
    assert float(body.get("cost") or 0) > 0, body
    assert isinstance(body.get("cost_breakdown"), list) and body["cost_breakdown"], body

