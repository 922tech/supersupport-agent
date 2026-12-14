from __future__ import annotations

import os
import uuid

from behave import given, then, when

from support.api_client import HarnessApi


def _ensure_api(context) -> HarnessApi:
    if not getattr(context, "api", None):
        context.api = HarnessApi(context.e2e.base_url)
    return context.api


def _mcp_servers() -> dict[str, str]:
    url = (
        os.environ.get("E2E_MCP_URL")
        or "http://127.0.0.1:18081/mcp"
    ).strip()
    return {"qa-mcp": url}


def _create_session(
    context,
    *,
    middle_n: int,
    context_window_budget: int | None = None,
    user_id: str,
    suffix: str = "",
    with_mcp: bool = False,
) -> dict:
    api = _ensure_api(context)
    # Always unique — create_session returns 409 on reuse.
    sid = f"qa-{context.e2e.run_id}-{suffix or 's'}-{uuid.uuid4().hex[:8]}"
    payload = {
        "system_prompt": "You are the QA harness agent.",
        "mcp_servers": _mcp_servers() if with_mcp else {},
        "max_messages": 100,
        "memory_enabled": True,
        "compress_prompt": "",
        "compress": {},
        "middle_n": middle_n,
        "context_window_budget": (
            int(context_window_budget)
            if context_window_budget is not None
            else int(getattr(context.e2e, "context_window_budget", 200))
        ),
        "session_id": sid,
    }
    body = api.create_session(payload)
    context.session_id = body["session_id"]
    context.user_id = user_id
    context.session = body
    return body


@given("the harness API is reachable")
def step_api_up(context):
    api = _ensure_api(context)
    r = api.health()
    assert r.status_code == 200, r.text


@when('I create a session with middle_n {middle_n:d} and user_id "{user_id}"')
def step_create_session(context, middle_n: int, user_id: str):
    _create_session(context, middle_n=middle_n, user_id=user_id, suffix="bootstrap")


@given('a session configured for realistic compression with user_id "{user_id}"')
def step_realistic_compress_session(context, user_id: str):
    middle_n = int(context.e2e.middle_n)
    _create_session(
        context,
        middle_n=middle_n,
        user_id=user_id,
        suffix="compress",
    )


@given('a HITL session with user_id "{user_id}"')
def step_hitl_session(context, user_id: str):
    _create_session(
        context,
        middle_n=int(context.e2e.middle_n),
        user_id=user_id,
        suffix="hitl",
        with_mcp=True,
    )


@when("I create a second session with the same user_id")
def step_second_session_same_user(context):
    first = context.session_id
    context.first_session_id = first
    _create_session(
        context,
        middle_n=int(context.e2e.middle_n),
        user_id=context.user_id,
        suffix="second",
    )
    context.second_session_id = context.session_id


@when('I create a second session with user_id "{user_id}"')
def step_second_session_other_user(context, user_id: str):
    context.first_session_id = context.session_id
    _create_session(
        context,
        middle_n=int(context.e2e.middle_n),
        user_id=user_id,
        suffix="second",
    )
    context.second_session_id = context.session_id
    context.user_id = user_id


@then("the session config roundtrips middle_n {middle_n:d}")
def step_roundtrip_middle_n(context, middle_n: int):
    got = _ensure_api(context).get_session(context.session_id)
    assert got["middle_n"] == middle_n


@then("no unexpected local session files exist")
def step_no_local_files(context):
    context.watch.assert_no_new_files()
