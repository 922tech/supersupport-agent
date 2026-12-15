"""Behave steps for agent bridge contract (+ @wip turn scenarios later)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from behave import given, then, when

# …/agent/tests/e2e/features/steps → parents[4] = agent/
_AGENT_ROOT = Path(__file__).resolve().parents[4]
if str(_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(_AGENT_ROOT))

from harness.bridge import (  # noqa: E402
    BridgeInput,
    BridgeOutput,
    StubAgentBridgeClient,
)
from support.fake_bridge import FakeAgentBridgeClient  # noqa: E402


def _fake(context) -> FakeAgentBridgeClient:
    client = getattr(context, "bridge_client", None)
    if not isinstance(client, FakeAgentBridgeClient):
        client = FakeAgentBridgeClient()
        context.bridge_client = client
    return client


@given("a controllable agent bridge client")
def step_controllable_bridge(context):
    context.bridge_client = FakeAgentBridgeClient()
    context.bridge_output = None
    context.bridge_input = None
    context.bridge_events = []
    context.bridge_aborted = False


@given("the stub agent bridge client")
def step_stub_bridge(context):
    context.bridge_client = StubAgentBridgeClient()
    context.bridge_output = None


@given("the bridge client will raise on run")
def step_bridge_raises(context):
    _fake(context).raise_on_run = True


@given("the bridge will emit events:")
def step_will_emit_events(context):
    rows = [{"event": row["event"], "message": row["message"]} for row in context.table]
    _fake(context).script_events(rows)


@given("the bridge final is:")
def step_given_final(context):
    _fake(context).script_final(json.loads(context.text))


@when("the bridge returns final:")
def step_bridge_returns_final_docstring(context):
    payload = json.loads(context.text)
    _fake(context).script_final(payload)
    context.bridge_output = BridgeOutput.from_payload(payload)


@when('the bridge returns final text "{text}"')
def step_bridge_returns_text(context, text: str):
    context.bridge_output = BridgeOutput.from_payload(text)


def _run_bridge(context, agent_id: str, phase: str) -> None:
    client = context.bridge_client
    inp = BridgeInput(phase=phase, session_id="s1", user_text="hi", draft="draft")
    context.bridge_input = inp
    events: list[dict] = []

    def _on_event(ev):
        events.append(ev)

    context.bridge_output = client.run(
        agent_id, inp, stream=True, on_event=_on_event
    )
    context.bridge_events = events
    if isinstance(client, FakeAgentBridgeClient):
        context.bridge_aborted = bool(client._abort)


@when('I run the bridge for agent "{agent_id}" with phase "{phase}"')
def step_run_bridge(context, agent_id: str, phase: str):
    _run_bridge(context, agent_id, phase)


@when('I run the bridge with an empty agent_id and phase "{phase}"')
def step_run_bridge_empty_agent(context, phase: str):
    _run_bridge(context, "", phase)


@when("I stop the bridge")
def step_stop_bridge(context):
    context.bridge_client.stop()
    client = context.bridge_client
    context.bridge_aborted = bool(
        getattr(client, "_abort", False) or getattr(client, "stopped", False)
    )


@when("the bridge streams events:")
def step_bridge_streams_table(context):
    rows = [{"event": row["event"], "message": row["message"]} for row in context.table]
    _fake(context).script_events(rows)


@when("the bridge final event is:")
def step_bridge_final_after_events(context):
    fake = _fake(context)
    payload = json.loads(context.text)
    fake.script_final(payload)
    events: list[dict] = []
    out = fake.run(
        "gate",
        BridgeInput(phase="post_draft", draft="draft"),
        stream=True,
        on_event=events.append,
    )
    context.bridge_events = events
    context.bridge_output = out


@when('I build a bridge input for phase "{phase}" round {round:d} of {max_feedback_calls:d}')
def step_build_input(context, phase: str, round: int, max_feedback_calls: int):
    context.bridge_input = BridgeInput(
        phase=phase,
        round=round,
        max_feedback_calls=max_feedback_calls,
        session_id="s1",
        user_text="q",
        draft="d",
        context={"n_last_turns": 2, "include": ["user"], "messages": []},
    )


@then("the bridge output approved is {value}")
def step_approved(context, value: str):
    expected = value.strip().lower() == "true"
    assert context.bridge_output is not None
    assert context.bridge_output.approved is expected, context.bridge_output


@then("the bridge output persist_history is {value}")
def step_persist(context, value: str):
    expected = value.strip().lower() == "true"
    assert context.bridge_output.persist_history is expected


@then("the bridge output feedback is JSON")
def step_feedback_json(context):
    fb = context.bridge_output.feedback
    assert isinstance(fb, (dict, list)), fb


@then('the bridge output feedback equals "{text}"')
def step_feedback_eq(context, text: str):
    assert context.bridge_output.feedback == text, context.bridge_output.feedback


@then('the bridge output history_content is "{text}"')
def step_history_content(context, text: str):
    assert context.bridge_output.history_content == text


@then("the bridge local abort flag is set")
def step_abort_flag(context):
    assert context.bridge_aborted, "expected local abort flag"


@then("stopping the bridge again does not raise")
def step_stop_again(context):
    context.bridge_client.stop()


@then("recorded reasoning events count is {n:d}")
def step_event_count(context, n: int):
    assert len(context.bridge_events) == n, context.bridge_events


@then("the bridge inputs JSON has keys:")
def step_keys_present(context):
    data = context.bridge_input.to_inputs()
    for row in context.table:
        assert row["key"] in data, data.keys()


@then('the bridge inputs JSON does not have key "{key}"')
def step_key_absent(context, key: str):
    data = context.bridge_input.to_inputs()
    assert key not in data, data.keys()
