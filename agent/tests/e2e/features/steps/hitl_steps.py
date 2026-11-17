from __future__ import annotations

import os
import threading
import time

import httpx
from behave import then, when

from harness.cipher import encrypt_mcp_credentials
from support.checkpoints import get_latest_checkpoint

_LAST_MOCK_URL = "http://127.0.0.1:18080/v1"


def _event(events: list[dict], typ: str) -> dict | None:
    for e in events or []:
        if e.get("type") == typ:
            return e
    return None


def _mcp_admin_base() -> str:
    port = os.environ.get("E2E_MCP_ADMIN_PORT", "18082")
    return f"http://127.0.0.1:{port}"


def _mcp_stats() -> dict:
    r = httpx.get(f"{_mcp_admin_base()}/_mock/stats", timeout=5.0)
    r.raise_for_status()
    return r.json()


def _mcp_hang(seconds: float) -> None:
    r = httpx.post(
        f"{_mcp_admin_base()}/_mock/hang",
        json={"seconds": seconds},
        timeout=5.0,
    )
    r.raise_for_status()


def _mcp_fail_next() -> None:
    r = httpx.post(f"{_mcp_admin_base()}/_mock/fail_next", json={}, timeout=5.0)
    r.raise_for_status()


def _mock_last_tool(context) -> dict:
    base = str(getattr(context.e2e, "mock_url", "") or _LAST_MOCK_URL).rstrip("/")
    r = httpx.get(f"{base}/_mock/last_tool", timeout=5.0)
    r.raise_for_status()
    return r.json()


def _hitl_turn_kwargs(context) -> dict:
    return {
        "approval_mode": "confirm",
        "mcp_tools": {"qa-mcp": ["write_record"]},
        "speak": False,
    }


def _seal_creds(context) -> tuple[str, str]:
    alias = str(getattr(context.e2e, "mcp_key_alias", "") or "voice-1")
    sealed = encrypt_mcp_credentials(
        alias, {"Authorization": "Bearer qa-e2e-token"}
    )
    return alias, sealed


def _stream_write_pause(context, text: str, *, with_auth: bool = False) -> None:
    kwargs = _hitl_turn_kwargs(context)
    if with_auth:
        alias, sealed = _seal_creds(context)
        kwargs["mcp_key_alias"] = alias
        kwargs["mcp_credentials"] = sealed
        context.mcp_key_alias = alias
        context.mcp_credentials = sealed
    events = context.api.turn_stream(
        text,
        session_id=context.session_id,
        user_id=getattr(context, "user_id", "") or "",
        **kwargs,
    )
    context.last_events = events
    paused = _event(events, "paused")
    assert paused is not None, events
    context.confirmation_id = str(paused.get("confirmation_id") or "")
    context.pending = paused.get("pending") or {}
    assert context.confirmation_id, paused
    context.mcp_calls_at_pause = int(_mcp_stats().get("calls") or 0)


def _wait_complete(context, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        state = context.api.get_state(context.session_id)
        if str(state.get("status") or "").lower() in ("complete", "completed"):
            return
        doc = get_latest_checkpoint(context.session_id) or {}
        if str(doc.get("status") or "").lower() == "complete":
            return
        time.sleep(0.4)
    raise AssertionError(
        f"not complete: {context.api.get_state(context.session_id)}"
    )


@when("I stream a turn that pauses for confirmation")
def step_stream_pause(context):
    _stream_write_pause(context, "[WRITE] please write the record")


@when("I stream a turn that pauses for confirmation with MCP auth")
def step_stream_pause_auth(context):
    _stream_write_pause(
        context, "[WRITE] please write the record", with_auth=True
    )


@when("I stream a chained write turn that pauses for confirmation")
def step_stream_chain_pause(context):
    _stream_write_pause(context, "[WRITE_CHAIN] write then write again")


@when("I immediately fetch session state")
def step_fetch_state(context):
    context.state = context.api.get_state(context.session_id)


@then("state matches the paused confirmation_id")
def step_state_matches(context):
    state = getattr(context, "state", None) or context.api.get_state(
        context.session_id
    )
    assert state.get("confirmation_id") == context.confirmation_id, state
    status = str(state.get("status") or "")
    assert "awaiting" in status.lower(), state


@when("I approve the confirmation")
def step_approve(context):
    before = int(_mcp_stats().get("calls") or 0)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events
    context.mcp_calls_after_approve = int(_mcp_stats().get("calls") or 0)
    assert context.mcp_calls_after_approve > before, (
        "approve must invoke MCP write_record once",
        before,
        context.mcp_calls_after_approve,
        events,
    )
    final = _event(events, "final")
    paused = _event(events, "paused")
    assert final is not None or paused is not None, events
    if paused is not None:
        context.previous_confirmation_id = context.confirmation_id
        context.confirmation_id = str(paused.get("confirmation_id") or "")
        context.pending = paused.get("pending") or {}


@when("I reject the confirmation")
def step_reject(context):
    context.mcp_calls_before_reject = int(_mcp_stats().get("calls") or 0)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="reject",
        reject_reason="user changed mind",
    )
    context.last_resume_events = events


@then("the tool result is USER_REJECTED and MCP was not called")
def step_user_rejected(context):
    events = getattr(context, "last_resume_events", []) or []
    assert _event(events, "final") is not None, events
    assert _event(events, "error") is None, events
    calls = int(_mcp_stats().get("calls") or 0)
    before = int(getattr(context, "mcp_calls_before_reject", 0) or 0)
    assert calls == before, (before, calls)
    # Continue-after-reject feeds USER_REJECTED into the mock as a tool message.
    deadline = time.time() + 10
    content = ""
    while time.time() < deadline:
        content = str(_mock_last_tool(context).get("content") or "")
        if "USER_REJECTED" in content:
            break
        time.sleep(0.3)
    assert "USER_REJECTED" in content, content
    _wait_complete(context)


@when("I approve with empty arguments")
def step_approve_empty_args(context):
    before = int(_mcp_stats().get("calls") or 0)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
        arguments={},
    )
    context.last_resume_events = events
    assert _event(events, "final") is not None, events
    assert int(_mcp_stats().get("calls") or 0) > before, events


@then("MCP received the pending write arguments")
def step_mcp_got_pending(context):
    pending = getattr(context, "pending", {}) or {}
    expected = dict(pending.get("arguments") or {})
    assert expected, pending
    got = dict(_mcp_stats().get("last_args") or {})
    assert got.get("path") == expected.get("path"), (expected, got)
    assert got.get("content") == expected.get("content"), (expected, got)


@when('I approve with override path "{path}" and content "{content}"')
def step_approve_override(context, path: str, content: str):
    before = int(_mcp_stats().get("calls") or 0)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
        arguments={"path": path, "content": content},
    )
    context.last_resume_events = events
    assert _event(events, "final") is not None, events
    assert int(_mcp_stats().get("calls") or 0) > before, events


@then('MCP received path "{path}" and content "{content}"')
def step_mcp_got_override(context, path: str, content: str):
    got = dict(_mcp_stats().get("last_args") or {})
    assert got.get("path") == path, got
    assert got.get("content") == content, got


@when("I approve while MCP will fail")
def step_approve_mcp_fail(context):
    _mcp_fail_next()
    before = int(_mcp_stats().get("calls") or 0)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events
    context.mcp_calls_after_approve = int(_mcp_stats().get("calls") or 0)
    assert context.mcp_calls_after_approve > before, (before, events)


@then("the turn completes with an MCP error tool result")
def step_mcp_error_result(context):
    events = getattr(context, "last_resume_events", []) or []
    assert _event(events, "final") is not None, events
    assert _event(events, "error") is None, events
    deadline = time.time() + 10
    content = ""
    while time.time() < deadline:
        content = str(_mock_last_tool(context).get("content") or "")
        if "MCP down" in content or (
            "ok" in content.lower() and "false" in content.lower()
        ):
            break
        time.sleep(0.3)
    assert "MCP down" in content or "error" in content.lower(), content
    _wait_complete(context)


@then("replaying resume does not call MCP again")
def step_replay_after_fail(context):
    calls_before = int(
        getattr(context, "mcp_calls_after_approve", _mcp_stats().get("calls"))
        or 0
    )
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events
    calls_after = int(_mcp_stats().get("calls") or 0)
    assert calls_after == calls_before, (calls_before, calls_after, events)


@when("I approve without MCP credentials")
def step_approve_no_creds(context):
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events


@then("the resume reports a credentials error")
def step_creds_error(context):
    events = getattr(context, "last_resume_events", []) or []
    err = _event(events, "error")
    assert err is not None, events
    msg = str(err.get("message") or "").lower()
    assert "credential" in msg or "mcp_key" in msg or "re-sent" in msg, err
    # Still awaiting — must not have completed the write.
    state = context.api.get_state(context.session_id)
    assert "awaiting" in str(state.get("status") or "").lower(), state


@then("the turn completes without a second MCP call on replay")
def step_replay_safe(context):
    calls_before = int(
        getattr(context, "mcp_calls_after_approve", _mcp_stats().get("calls"))
        or 0
    )
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events
    calls_after = int(_mcp_stats().get("calls") or 0)
    assert calls_after == calls_before, (calls_before, calls_after, events)
    assert _event(events, "error") is None, events


@when("approving causes another write pause")
def step_approve_chain(context):
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events
    context.previous_confirmation_id = context.confirmation_id
    paused = _event(events, "paused")
    assert paused is not None, events
    context.confirmation_id = str(paused.get("confirmation_id") or "")
    assert context.confirmation_id
    assert context.confirmation_id != context.previous_confirmation_id


@then("the previous confirmation is complete before the new awaiting checkpoint")
def step_prev_complete(context):
    prev = getattr(context, "previous_confirmation_id", "")
    assert prev
    deadline = time.time() + 20
    while time.time() < deadline:
        state = context.api.get_state(context.session_id)
        if (
            state.get("confirmation_id") == context.confirmation_id
            and "awaiting" in str(state.get("status") or "").lower()
        ):
            assert state.get("confirmation_id") != prev
            return
        time.sleep(0.3)
    raise AssertionError(
        f"new awaiting not visible: {context.api.get_state(context.session_id)}"
    )


@when("I start a new turn with different text")
def step_new_turn_supersede(context):
    context.old_confirmation_id = context.confirmation_id
    events = context.api.turn_stream(
        "[CHAT] never mind, different question",
        session_id=context.session_id,
        user_id=getattr(context, "user_id", "") or "",
        **_hitl_turn_kwargs(context),
    )
    context.last_events = events
    assert _event(events, "error") is None, events


@then("resuming the old confirmation_id reports superseded")
def step_old_superseded(context):
    cid = getattr(context, "old_confirmation_id", "") or context.confirmation_id
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=cid,
        decision="approve",
    )
    context.last_resume_events = events
    final = _event(events, "final")
    text = str((final or {}).get("reply") or "")
    if "superseded" in text.lower():
        return
    doc = get_latest_checkpoint(context.session_id) or {}
    blob = str(doc.get("status") or "") + text + str(events)
    assert "superseded" in blob.lower(), (events, doc)


@when("I approve after the resume claim TTL expires")
def step_approve_after_ttl(context):
    ttl = float(getattr(context.e2e, "ttl_seconds", 5) or 5)
    calls_before = int(_mcp_stats().get("calls") or 0)
    # First approve wins the claim then hangs inside MCP past TTL.
    _mcp_hang(ttl + 30)

    def _hanging_approve() -> None:
        try:
            context.api.resume_stream(
                session_id=context.session_id,
                confirmation_id=context.confirmation_id,
                decision="approve",
            )
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_hanging_approve, daemon=True).start()
    # Wait until the winner has claimed and entered the MCP hang.
    deadline = time.time() + 15
    while time.time() < deadline:
        if int(_mcp_stats().get("calls") or 0) > calls_before:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("hanging approve never reached MCP")
    time.sleep(ttl + 1.5)
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
    )
    context.last_resume_events = events


@then("tool outcome is timed out, and the checkpoint is no longer awaiting")
def step_timed_out(context):
    events = getattr(context, "last_resume_events", []) or []
    timed = _event(events, "tool_timed_out")
    assert timed is not None, events
    _wait_complete(context)
