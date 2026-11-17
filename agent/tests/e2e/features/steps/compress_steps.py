from __future__ import annotations

import time

import httpx
from behave import given, then, when

from support.checkpoints import get_latest_checkpoint, wait_for_checkpoint


def _compressed_nonempty(doc: dict) -> bool:
    return bool(str(doc.get("compressed") or "").strip())


def _mock_summarizer(context) -> dict:
    base = context.e2e.mock_admin_base
    r = httpx.get(f"{base}/_mock/summarizer", timeout=10.0)
    r.raise_for_status()
    return r.json()


def _set_mock_mode(context, mode: str) -> None:
    base = context.e2e.mock_admin_base
    r = httpx.post(f"{base}/_mock/mode", json={"mode": mode}, timeout=10.0)
    r.raise_for_status()


def _chat_until_overflow(
    context,
    *,
    require_new_summarizer_call: bool = False,
) -> dict:
    """Drive turns until middle overflow is observable on the checkpoint.

    First overflow: wait for a non-empty ``compressed`` note.
    Later overflow: wait until the mock summarizer call count increases
    (works for success and timeout/reject paths where F4 may not change).
    """
    api = context.api
    sid = context.session_id
    uid = getattr(context, "user_id", "") or ""
    use_mock = bool(getattr(context, "e2e", None) and context.e2e.llm == "mock")
    before_calls = 0
    if use_mock:
        before_calls = int(_mock_summarizer(context).get("calls", 0) or 0)

    start = get_latest_checkpoint(sid)
    start_note = str((start or {}).get("compressed") or "").strip()
    max_turns = int(context.e2e.max_overflow_turns)

    for i in range(max_turns):
        context.last_turn = api.turn(
            f"[CHAT] soak turn {i} filler for middle window growth",
            session_id=sid,
            user_id=uid,
        )
        time.sleep(0.35)
        doc = get_latest_checkpoint(sid)
        if doc is None:
            continue
        note = str(doc.get("compressed") or "").strip()
        if not note:
            continue

        if require_new_summarizer_call:
            if use_mock:
                calls = int(_mock_summarizer(context).get("calls", 0) or 0)
                if calls <= before_calls:
                    continue
            elif note == start_note:
                # Real LLM: best-effort — need a different note or enough turns.
                continue
        context.checkpoint = doc
        context.compress_events.append(note)
        return doc

    raise AssertionError(
        f"middle window did not overflow within {max_turns} turns "
        f"(start_note={start_note!r}, last={get_latest_checkpoint(sid)!r})"
    )


@when("I chat until the middle window overflows")
def step_chat_until_overflow(context):
    context.checkpoint = _chat_until_overflow(context)


@when("I chat until the middle window overflows again")
def step_chat_until_overflow_again(context):
    context.checkpoint = _chat_until_overflow(
        context,
        require_new_summarizer_call=True,
    )


@given("compression has happened once")
def step_compression_once(context):
    if getattr(context, "checkpoint", None) and _compressed_nonempty(
        context.checkpoint
    ):
        return
    context.checkpoint = _chat_until_overflow(context)


@given("I remember the current compressed note")
def step_remember_note(context):
    doc = context.checkpoint or get_latest_checkpoint(context.session_id)
    assert doc is not None, "no checkpoint to remember"
    note = str(doc.get("compressed") or "").strip()
    assert note, "compressed note empty"
    context.remembered_compressed = note


@when("the next summarizer call times out")
def step_next_sum_timeout(context):
    _set_mock_mode(context, "timeout")


@when("the summarizer returns a large JSON line")
def step_next_sum_reject(context):
    _set_mock_mode(context, "reject_json")


@when("a turn would exceed the total context budget")
def step_budget_pressure(context):
    # Fat utterance; Settings.budget_total must be low in QA env for shed.
    # Always assert F4 survives afterward.
    fat = "FAT " + ("x" * 8000)
    context.last_turn = context.api.turn(
        fat,
        session_id=context.session_id,
        user_id=getattr(context, "user_id", "") or "",
    )
    context.checkpoint = wait_for_checkpoint(
        context.session_id,
        predicate=lambda d: True,
        timeout_s=20.0,
    )


@then("the compressed note is non-empty")
def step_compressed_nonempty(context):
    doc = context.checkpoint or get_latest_checkpoint(context.session_id)
    assert doc is not None, "no checkpoint"
    assert _compressed_nonempty(doc), doc


@then("the compressed note is still non-empty")
def step_compressed_still_nonempty(context):
    step_compressed_nonempty(context)


@then("the checkpoint was_compressed flag is true")
def step_was_compressed(context):
    doc = context.checkpoint or get_latest_checkpoint(context.session_id)
    assert doc is not None
    assert bool(doc.get("was_compressed")), doc


@then("the summarizer request did not include the prior compressed note")
def step_no_prior_merge(context):
    snap = _mock_summarizer(context)
    assert snap.get("calls", 0) >= 1, snap
    assert not snap.get("had_prior"), snap


@then("the compressed note is unchanged from what I remembered")
def step_unchanged_from_remembered(context):
    expected = getattr(context, "remembered_compressed", "")
    assert expected, "nothing remembered"
    doc = get_latest_checkpoint(context.session_id)
    assert doc is not None
    got = str(doc.get("compressed") or "").strip()
    assert got == expected, (expected, got)
    context.checkpoint = doc


@then("the user turn still completes")
def step_turn_completes(context):
    turn = getattr(context, "last_turn", None)
    assert turn is not None, "no turn recorded"
    status = str(turn.get("status") or "")
    assert status in ("", "complete", "COMPLETE") or turn.get(
        "reply"
    ) is not None, turn
