from __future__ import annotations

from behave import then, when


@given('I write AGENT.md content "{content}" for user_id "{user_id}"')
@when('I write AGENT.md content "{content}" for user_id "{user_id}"')
def step_write_agent_md(context, content: str, user_id: str):
    r = context.api.put_memory(
        target="agent",
        content=content,
        user_id=user_id,
        session_id=getattr(context, "session_id", "") or "",
    )
    assert r.status_code < 400, r.text
    context.last_memory_response = r


@when("I write AGENT.md without a user_id")
def step_write_agent_no_user(context):
    r = context.api.put_memory(
        target="agent",
        content="should fail",
        user_id=None,
    )
    context.last_memory_response = r


@then('AGENT.md for user_id "{user_id}" contains "{snippet}"')
def step_agent_contains(context, user_id: str, snippet: str):
    r = context.api.get_memory(target="agent", user_id=user_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert snippet in str(body.get("content") or ""), body


@then('AGENT.md for user_id "{user_id}" does not contain "{snippet}"')
def step_agent_not_contains(context, user_id: str, snippet: str):
    r = context.api.get_memory(target="agent", user_id=user_id)
    assert r.status_code == 200, r.text
    body = r.json()
    assert snippet not in str(body.get("content") or ""), body


@then("the memory API returns client error")
def step_memory_client_error(context):
    r = context.last_memory_response
    assert r is not None
    assert 400 <= r.status_code < 500, (r.status_code, r.text)
