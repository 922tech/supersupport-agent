"""Behave glue for controlled ScenarioCase / World / Trace scenarios."""

from __future__ import annotations

import json

import httpx
import os
import time

from behave import given, then, when

from support.llm_guard import assert_real_llm_not_mock, resolve_openrouter_base_url
from support.scenario import (
    CheckpointSeed,
    ExpectTrajectory,
    HistorySeedMessage,
    LedgerSeed,
    ScenarioCase,
    Step,
    World,
    load_scenario_case,
    harvest_tools_from_history,
    match_trajectory,
)


def _case(context) -> ScenarioCase:
    if not getattr(context, "case", None):
        context.case = ScenarioCase.empty(
            title=getattr(context, "scenario_name", "") or "",
            tags=list(getattr(context, "scenario_tags", []) or []),
        )
    return context.case


def _world(context) -> World:
    if not getattr(context, "world", None):
        context.world = World()
    return context.world


def _trace_record(context, kind: str, **fields) -> None:
    tr = getattr(context, "trace", None)
    if tr is not None:
        tr.record(kind, **fields)




def _pending_from_event(event: dict) -> dict:
    """confirmation_required spreads pending at top level; paused nests it."""
    nested = event.get("pending")
    if isinstance(nested, dict) and (
        nested.get("tool_name") or nested.get("confirmation_id") or nested.get("server")
    ):
        return dict(nested)
    return {
        k: v
        for k, v in event.items()
        if k
        not in (
            "type",
            "session_id",
            "text",
            "reply",
            "message",
        )
    }


def _mcp_admin_base() -> str:
    import os

    return (
        os.environ.get("E2E_MCP_ADMIN_URL")
        or f"http://127.0.0.1:{os.environ.get('E2E_MCP_ADMIN_PORT', '18082')}"
    ).rstrip("/")


def _mcp_stats() -> dict:
    r = httpx.get(f"{_mcp_admin_base()}/_mock/stats", timeout=5.0)
    r.raise_for_status()
    return r.json()


def _record_tools(context, tools: list[dict]) -> None:
    tr = getattr(context, "trace", None)
    if tr is None:
        return
    existing = {
        (str(e.get("name")), str(e.get("id") or ""), str(e.get("source") or ""))
        for e in tr.tools()
    }
    for tool in tools:
        key = (
            str(tool.get("name") or ""),
            str(tool.get("id") or ""),
            str(tool.get("source") or ""),
        )
        if not key[0] or key in existing:
            continue
        existing.add(key)
        tr.record("tool", **tool)


def _sync_tools_from_history(context, *, timeout_s: float = 10.0) -> list[dict]:
    """Poll history worker until tool rows appear or timeout; merge into trace."""
    sid = getattr(context, "session_id", "") or ""
    if not sid:
        return []
    deadline = time.time() + timeout_s
    last: list[dict] = []
    while time.time() < deadline:
        try:
            last = harvest_tools_from_history(sid)
        except Exception:  # noqa: BLE001
            last = []
        if last:
            _record_tools(context, last)
            return last
        time.sleep(0.3)
    return last


def _record_pause_tools(context, pending: dict) -> None:
    """Record local call_mcp_tool plus MCP tool_name from HITL pending."""
    mcp_tool = str(pending.get("tool_name") or pending.get("name") or "").strip()
    tid = str(pending.get("tool_call_id") or pending.get("call_id") or "")
    args = pending.get("arguments") or pending.get("args") or {}
    tools = [
        {
            "name": "call_mcp_tool",
            "args": {
                "server": pending.get("server") or "",
                "tool_name": mcp_tool,
                "arguments": args,
            },
            "id": tid,
            "source": "confirmation_required",
        }
    ]
    if mcp_tool and mcp_tool != "call_mcp_tool":
        tools.append(
            {
                "name": mcp_tool,
                "args": args if isinstance(args, dict) else {},
                "id": tid,
                "source": "confirmation_required_mcp",
            }
        )
    _record_tools(context, tools)



def _resolve_run_model(context) -> str:
    """Prefer -D model / E2E_MODEL, else YAML run.model."""
    from_cli = str(getattr(context.e2e, "model", "") or "").strip()
    case = getattr(context, "case", None)
    from_case = str(getattr(getattr(case, "run", None), "model", "") or "").strip()
    model = from_cli or from_case
    if case is not None:
        case.run.model = model
    if from_cli == "" and model:
        context.e2e.model = model
    return model


@given("a controlled scenario")
def step_controlled_scenario(context):
    tags = list(getattr(context, "scenario_tags", []) or [])
    title = getattr(context, "scenario_name", "") or ""
    context.case = ScenarioCase.empty(title=title, tags=tags)
    if getattr(context, "trace", None) is not None:
        context.trace.scenario_id = context.case.meta.id



@given('the controlled scenario from "{path}"')
def step_controlled_scenario_from_yaml(context, path: str):
    """Load declarative ScenarioCase YAML and World.apply(setup)."""
    case = load_scenario_case(path)
    # Prefer Gherkin tags/name when present; keep YAML meta otherwise.
    tags = list(getattr(context, "scenario_tags", []) or [])
    if tags:
        case.meta.tags = list(dict.fromkeys([*case.meta.tags, *tags]))
    title = getattr(context, "scenario_name", "") or ""
    if title and not case.meta.title:
        case.meta.title = title
    context.case = case
    if getattr(context, "trace", None) is not None:
        context.trace.scenario_id = case.meta.id or case.meta.title
    model = _resolve_run_model(context)
    tags = set(getattr(context, "scenario_tags", []) or [])
    if ("real" in tags or case.run.llm == "real") and not model:
        raise AssertionError(
            "real scenario needs a model: set run.model in the YAML case "
            "or pass -D model=... / E2E_MODEL (must match harness OPENROUTER_MODEL)"
        )
    if "real" in tags or case.run.llm == "real":
        assert_real_llm_not_mock(
            openrouter_base_url=resolve_openrouter_base_url(),
        )
    _trace_record(context, "setup", action="run_policy", llm=case.run.llm, model=model)
    _world(context).apply(context, case.setup)

def _kv_rows(table):
    """Vertical key/value table; works with or without a key|value header row."""
    rows = list(table)
    if not rows:
        return
    first_key = str(rows[0][0]).strip().lower()
    first_val = str(rows[0][1]).strip().lower()
    # If first data row looks like a header, skip it (behave already did — no-op).
    # Behave uses row 0 as headings, so rows[0] is already the first data row.
    # When authors write | key | value | then first data is real; when they write
    # | user_id | qa | as first line, behave treats user_id/qa as headings and
    # drops that pair — so require an explicit key|value header in features.
    for row in rows:
        yield str(row[0]).strip(), str(row[1]).strip()


@given("a controlled session:")
def step_controlled_session(context):
    case = _case(context)
    setup = case.setup
    for key, val in _kv_rows(context.table):
        if key == "user_id":
            setup.user_id = val
        elif key == "middle_n":
            setup.middle_n = int(val)
        elif key == "context_window_budget":
            setup.context_window_budget = int(val)
        elif key == "max_messages":
            setup.max_messages = int(val)
        elif key == "approval_mode":
            setup.approval_mode = val
        elif key == "mcp_tools":
            setup.mcp_tools = val
        elif key == "system_prompt":
            setup.system_prompt = val
        elif key == "mcp_auth":
            setup.mcp_auth = val.lower() in ("1", "true", "yes")
        elif key == "memory_enabled":
            setup.memory_enabled = val.lower() in ("1", "true", "yes")
        elif key == "ltm_enabled":
            setup.ltm_enabled = val.lower() in ("1", "true", "yes")
    _world(context).apply(context, setup)


@given("the seed ledger:")
def step_seed_ledger(context):
    case = _case(context)
    entries = []
    for row in context.table:
        desc = row["description"] if "description" in context.table.headings else ""
        entries.append(
            LedgerSeed(key=row["key"], value=row["value"], description=desc or "")
        )
    case.setup.seed.ledger.extend(entries)
    if getattr(context, "session_id", ""):
        _world(context).seed_ledger(
            context.api,
            context.session_id,
            entries,
            user_id=context.user_id,
            trace=getattr(context, "trace", None),
        )


@given("the seed history:")
def step_seed_history(context):
    case = _case(context)
    msgs: list[HistorySeedMessage] = []
    headings = set(context.table.headings)
    for row in context.table:
        turn_index = None
        if "turn_index" in headings and (row["turn_index"] or "").strip() != "":
            turn_index = int(row["turn_index"])
        msgs.append(
            HistorySeedMessage(
                role=row["role"],
                content=row["content"],
                turn_index=turn_index,
                tool_name=row["tool_name"] if "tool_name" in headings else "",
                tool_call_id=row["tool_call_id"] if "tool_call_id" in headings else "",
                tool_calls_json=(
                    row["tool_calls_json"] if "tool_calls_json" in headings else ""
                ),
            )
        )
    case.setup.seed.history.extend(msgs)
    if getattr(context, "session_id", ""):
        _world(context).seed_history(
            context.session_id,
            msgs,
            user_id=context.user_id,
            trace=getattr(context, "trace", None),
        )


@given("the seed checkpoint:")
def step_seed_checkpoint(context):
    case = _case(context)
    fields: dict = {}
    extra: dict[str, str] = {}
    known = {
        "status",
        "turn_index",
        "user_text",
        "reply",
        "was_compressed",
        "compressed_through",
        "compressed",
        "user_md",
        "agent_md",
        "confirmation_id",
        "mcp_auth",
    }
    for key, val in _kv_rows(context.table):
        if key not in known:
            extra[key] = val
            continue
        if key in ("turn_index", "compressed_through"):
            fields[key] = int(val)
        elif key in ("was_compressed", "mcp_auth"):
            fields[key] = val.lower() in ("1", "true", "yes")
        else:
            fields[key] = val
    seed = CheckpointSeed(extra_floors=extra, **fields)
    case.setup.seed.checkpoint = seed
    if getattr(context, "session_id", ""):
        _world(context).seed_checkpoint(
            context.session_id,
            seed,
            user_id=context.user_id,
            trace=getattr(context, "trace", None),
        )


@when('the scenario user says "{text}"')
def step_scenario_user_says(context, text: str):
    case = _case(context)
    case.script.append(Step(kind="turn", payload={"text": text}))
    kwargs = {}
    mode = getattr(context, "approval_mode", None) or case.setup.approval_mode
    if mode:
        kwargs["approval_mode"] = mode
    tools = getattr(context, "mcp_tools", None) or case.setup.mcp_tools
    if tools and tools != "all":
        # allow "server:tool" shorthand → {server: [tool]}
        if isinstance(tools, str) and ":" in tools and tools.count(":") == 1:
            server, tool = tools.split(":", 1)
            kwargs["mcp_tools"] = {server: [tool]}
        else:
            kwargs["mcp_tools"] = tools
    t0 = time.time()
    events = context.api.turn_stream(
        text,
        session_id=context.session_id,
        user_id=context.user_id,
        **kwargs,
    )
    context.last_events = events
    paused = next(
        (e for e in events if e.get("type") == "confirmation_required"), None
    )
    if paused is None:
        paused = next((e for e in events if e.get("type") == "paused"), None)
    if paused:
        context.pending = _pending_from_event(paused)
        context.confirmation_id = str(
            paused.get("confirmation_id")
            or context.pending.get("confirmation_id")
            or ""
        )
    else:
        context.pending = {}
    reply = ""
    for e in events:
        if e.get("type") == "token":
            reply += str(e.get("text") or "")
        if e.get("type") == "final":
            reply = str(e.get("reply") or reply)
    context.last_reply = reply
    if getattr(context.e2e, "llm", "") == "real":
        assert_real_llm_not_mock(
            reply=reply,
            openrouter_base_url=resolve_openrouter_base_url(),
        )
    _trace_record(
        context,
        "turn",
        text=text,
        reply=reply,
        latency_ms=int((time.time() - t0) * 1000),
        paused=bool(paused),
        confirmation_id=getattr(context, "confirmation_id", "") or "",
    )
    if paused:
        pending = getattr(context, "pending", None) or {}
        _record_pause_tools(context, pending)
        _trace_record(
            context,
            "hitl",
            action="pause",
            confirmation_id=context.confirmation_id,
            pending=pending,
        )
    else:
        _sync_tools_from_history(context, timeout_s=12.0)


@when("I scenario-approve the confirmation")
def step_scenario_approve(context):
    _case(context).script.append(Step(kind="resume", payload={"decision": "approve"}))
    kwargs = {}
    if getattr(context, "mcp_key_alias", None) and getattr(
        context, "mcp_credentials", None
    ):
        kwargs["mcp_key_alias"] = context.mcp_key_alias
        kwargs["mcp_credentials"] = context.mcp_credentials
    events = context.api.resume_stream(
        session_id=context.session_id,
        confirmation_id=context.confirmation_id,
        decision="approve",
        **kwargs,
    )
    context.last_events = events
    _trace_record(
        context, "hitl", action="approve", confirmation_id=context.confirmation_id
    )
    _sync_tools_from_history(context, timeout_s=12.0)


@then('the scenario setup has user_id "{user_id}"')
def step_setup_user(context, user_id: str):
    assert context.case.setup.user_id == user_id
    assert context.user_id == user_id
    _trace_record(context, "expect", name="setup_user_id", pass_=True)


@then("the scenario session exists")
def step_session_exists(context):
    assert context.session_id, "no session_id after World.apply"
    got = context.api.get_session(context.session_id)
    assert got.get("session_id") == context.session_id
    _trace_record(context, "expect", name="session_exists", pass_=True)


@then('the seed ledger key "{key}" equals "{value}"')
def step_ledger_equals(context, key: str, value: str):
    out = context.api.call_tool(
        "ledger_get",
        {"keys": key},
        session_id=context.session_id,
        user_id=context.user_id,
    )
    raw = out.get("output") or out.get("result") or out
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
    else:
        payload = dict(raw)
    entries = payload.get("entries") or []
    by_key = {}
    if isinstance(entries, list):
        for e in entries:
            if isinstance(e, dict) and e.get("key"):
                by_key[str(e["key"])] = e.get("value")
    assert by_key.get(key) == value, (key, value, payload)
    _trace_record(context, "expect", name="ledger", key=key, value=value, pass_=True)


@then("seeded history has {count:d} messages")
def step_history_count(context, count: int):
    body = context.api.get_history(context.session_id)
    msgs = body.get("messages") or []
    assert len(msgs) == count, (len(msgs), body)
    _trace_record(context, "expect", name="history_count", count=count, pass_=True)


@then('seeded history contains a {role} message with "{snippet}"')
def step_history_contains(context, role: str, snippet: str):
    body = context.api.get_history(context.session_id)
    msgs = body.get("messages") or []
    hit = [
        m
        for m in msgs
        if str(m.get("role")) == role and snippet in str(m.get("content") or "")
    ]
    assert hit, (role, snippet, msgs)
    _trace_record(
        context, "expect", name="history_contains", role=role, snippet=snippet, pass_=True
    )


@then('the seeded checkpoint status is "{status}"')
def step_checkpoint_status(context, status: str):
    state = context.api.get_state(context.session_id)
    assert str(state.get("status") or "") == status, state
    _trace_record(
        context, "expect", name="checkpoint_status", status=status, pass_=True
    )


@then("the seeded checkpoint was compressed")
def step_checkpoint_compressed(context):
    # state endpoint may not expose was_compressed — read via harness repo
    from harness.session import get_harness_session

    latest = get_harness_session().checkpoint.get_latest(context.session_id)
    assert latest is not None, "no checkpoint"
    assert bool(latest.get("was_compressed")), latest
    assert str(latest.get("compressed") or "").strip(), latest
    _trace_record(context, "expect", name="checkpoint_compressed", pass_=True)

@then("the scenario reply is non-empty")
def step_reply_nonempty(context):
    reply = str(getattr(context, "last_reply", "") or "").strip()
    assert reply, f"empty reply; events={getattr(context, 'last_events', None)}"
    _trace_record(context, "expect", name="reply_nonempty", pass_=True, chars=len(reply))


@then("the scenario checkpoint is complete")
def step_scenario_checkpoint_complete(context):
    # commit_turn enqueues checkpoint async — poll past worker lag (idle = none yet).
    deadline = time.time() + 15.0
    state: dict = {}
    status = ""
    while time.time() < deadline:
        state = context.api.get_state(context.session_id)
        status = str(state.get("status") or "").lower()
        if status in ("complete", "completed"):
            _trace_record(
                context, "expect", name="checkpoint_complete", pass_=True, status=status
            )
            return
        if "awaiting" in status:
            break
        time.sleep(0.25)
    raise AssertionError(f"checkpoint not complete within 15s: {state}")


@then('the scenario run model is "{model}"')
def step_run_model_is(context, model: str):
    got = _resolve_run_model(context)
    assert got == model, (got, model)
    _trace_record(context, "expect", name="run_model", model=got, pass_=True)

@then("the scenario is awaiting confirmation")
def step_scenario_awaiting(context):
    assert getattr(context, "confirmation_id", ""), (
        f"no confirmation_id; events={getattr(context, 'last_events', None)}"
    )
    state = context.api.get_state(context.session_id)
    status = str(state.get("status") or "").lower()
    assert "awaiting" in status, state
    _trace_record(context, "expect", name="awaiting", pass_=True, status=status)


@then('the scenario trajectory required tool "{tool}"')
def step_traj_required(context, tool: str):
    case = _case(context)
    if tool not in case.expect.trajectory.required_tools:
        case.expect.trajectory.required_tools.append(tool)
    tools = []
    tr = getattr(context, "trace", None)
    if tr is not None:
        tools = tr.tools()
    reasons = match_trajectory(tools, case.expect.trajectory)
    assert not reasons, reasons
    _trace_record(
        context, "expect", name="trajectory_required", tool=tool, pass_=True
    )

@then("the scenario trajectory matches the case expect")
def step_traj_matches_case(context):
    case = _case(context)
    # Refresh from history so YAML required_tools like ledger_get are visible.
    _sync_tools_from_history(context, timeout_s=8.0)
    tools = []
    tr = getattr(context, "trace", None)
    if tr is not None:
        tools = tr.tools()
    reasons = match_trajectory(tools, case.expect.trajectory)
    assert not reasons, reasons
    if case.expect.trajectory.paused_before_write is True:
        assert getattr(context, "confirmation_id", "") or any(
            e.get("kind") == "hitl" and e.get("action") == "pause"
            for e in (tr.events if tr else [])
        ), "expected HITL pause before write"
    _trace_record(context, "expect", name="trajectory_case", pass_=True)


@then("the scenario MCP write was invoked")
def step_mcp_write_invoked(context):
    stats = _mcp_stats()
    calls = int(stats.get("calls") or 0)
    assert calls >= 1, stats
    expect = _case(context).expect.state
    if expect.mcp_calls_min is not None:
        assert calls >= int(expect.mcp_calls_min), (calls, expect.mcp_calls_min, stats)
    _trace_record(
        context, "expect", name="mcp_write_invoked", pass_=True, calls=calls
    )
