"""Unit tests for bridge packer, persist_history flush, pre_turn, abort stop."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

_E2E = Path(__file__).resolve().parent / "e2e"
if str(_E2E) not in sys.path:
    sys.path.insert(0, str(_E2E))

from harness.bridge import (  # noqa: E402
    BridgeBinding,
    BridgeOutput,
    BridgesConfig,
    history_content_from_output,
    pack_bridge_context,
)
from harness.hooks import BeforeTurnPatch  # noqa: E402
from harness.session import HarnessSession  # noqa: E402
from harness.turn import TurnService  # noqa: E402
from harness.turn_scope import (  # noqa: E402
    TurnBridgeRuntime,
    append_bridge_history,
    bind_turn_bridge_runtime,
    bind_turn_scope,
    make_turn_scope,
    reset_turn_bridge_runtime,
    stop_active_bridge,
)
from support.fake_bridge import FakeAgentBridgeClient  # noqa: E402
from tests.fake_graph import FakeSupportAgentGraph  # noqa: E402
from tests.fakes import (  # noqa: E402
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
)


@dataclass(frozen=True)
class _Msg:
    role: str
    content: str
    tool_name: str = ""
    tool_call_id: str = ""
    tool_calls_json: str = ""


def _turns(*groups):
    return [list(g) for g in groups]


def test_pack_bridge_context_include_and_n_last():
    turns = _turns(
        [_Msg("user", "u0"), _Msg("assistant", "a0"), _Msg("tool", "t0", tool_name="x")],
        [_Msg("user", "u1"), _Msg("assistant", "a1")],
        [_Msg("user", "u2"), _Msg("assistant", "a2"), _Msg("tool", "t2", tool_name="y")],
    )
    packed = pack_bridge_context(
        structured_turns=turns,
        n_last_turns=2,
        include=("user", "assistant"),
    )
    roles = [m["role"] for m in packed]
    contents = [m["content"] for m in packed]
    assert "tool" not in roles
    assert contents == ["u1", "a1", "u2", "a2"]


def test_pack_bridge_context_clamps_n_last():
    turns = _turns(*[[_Msg("user", f"u{i}")] for i in range(5)])
    packed = pack_bridge_context(
        structured_turns=turns,
        n_last_turns=9999,
        include=("user",),
    )
    assert len(packed) == 5


def test_pack_bridge_context_zero_turns():
    turns = _turns([_Msg("user", "u0")])
    packed = pack_bridge_context(
        structured_turns=turns,
        n_last_turns=0,
        include=("user",),
    )
    assert packed == []


def test_pack_bridge_context_appends_in_turn_messages():
    turns = _turns([_Msg("user", "old")])
    packed = pack_bridge_context(
        structured_turns=turns,
        n_last_turns=6,
        include=("user", "assistant"),
        in_turn_messages=[_Msg("assistant", "draft")],
    )
    assert [m["content"] for m in packed] == ["old", "draft"]


def test_history_content_from_output_prefers_explicit():
    out = BridgeOutput(
        approved=True,
        feedback="fb",
        persist_history=True,
        history_content="audit",
    )
    assert history_content_from_output(out) == "audit"


def _svc_with_fake_bridge(monkeypatch, fake: FakeAgentBridgeClient):
    import harness.turn as turn_mod

    monkeypatch.setattr(turn_mod, "get_agent_bridge", lambda: fake)
    hs = HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=None,
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )
    graph = FakeSupportAgentGraph()
    ts = TurnService(session=hs, graph=graph)
    return hs, ts, graph


def test_persist_history_true_flushes_at_commit(monkeypatch):
    fake = FakeAgentBridgeClient()
    hs, ts, _graph = _svc_with_fake_bridge(monkeypatch, fake)
    sid = "bridge-persist"
    hs.create_session(session_id=sid, system_prompt="hi")
    scope = make_turn_scope(session_id=sid)
    with bind_turn_scope(scope):
        append_bridge_history("audit ok", phase="post_draft", round=1)
        rows = ts._bridge_extra_history_rows()
        assert len(rows) == 1
        assert rows[0].role == "system"
        assert rows[0].tool_name == "bridge"
        assert rows[0].content == "audit ok"
        hs.commit_turn(
            sid,
            user_text="hello",
            assistant_text="world",
            messages=[],
            reply="world",
            extra_history_rows=rows,
        )
    # History is persisted synchronously at commit_turn.
    msgs, _ = hs.history.list_session(sid)
    bridge_rows = [m for m in msgs if m.tool_name == "bridge"]
    assert len(bridge_rows) == 1
    assert bridge_rows[0].content == "audit ok"
    assert bridge_rows[0].role == "system"


def test_persist_history_false_skips(monkeypatch):
    hs, ts, _graph = _svc_with_fake_bridge(monkeypatch, FakeAgentBridgeClient())
    scope = make_turn_scope(session_id="s-skip")
    with bind_turn_scope(scope):
        assert ts._bridge_extra_history_rows() == []


def test_pre_turn_abort_skips_agent(monkeypatch):
    fake = FakeAgentBridgeClient()
    fake.script_final({"approved": False, "feedback": "blocked"})
    hs, ts, graph = _svc_with_fake_bridge(monkeypatch, fake)
    sid = "pre-abort"
    bridges = BridgesConfig(
        pre_turn=BridgeBinding(
            enabled=True,
            canvas_id="qa-prep",
            on_reject="abort_turn",
        )
    )
    hs.create_session(session_id=sid, system_prompt="hi", bridges=bridges)
    result = ts.handle("hello", sid, bridges=bridges)
    assert graph.run_calls == 0
    assert len(fake.calls) == 1
    assert fake.calls[0]["input"]["phase"] == "pre_turn"
    assert result.reply


def test_pre_turn_continue_on_reject(monkeypatch):
    fake = FakeAgentBridgeClient()
    fake.script_final({"approved": False, "feedback": "add context"})
    hs, ts, _graph = _svc_with_fake_bridge(monkeypatch, fake)
    sid = "pre-cont"
    hs.create_session(session_id=sid, system_prompt="hi")
    scope = make_turn_scope(
        session_id=sid,
        hooks_enabled=True,
        bridges=BridgesConfig(
            pre_turn=BridgeBinding(
                enabled=True,
                canvas_id="qa-prep",
                on_reject="continue",
            )
        ),
    )
    with bind_turn_scope(scope):
        patch = BeforeTurnPatch()
        patch2, abort = ts._run_pre_turn_bridge(
            scope=scope, user_text="hi", patch=patch
        )
        assert abort is None
        assert any("add context" in (m.content or "") for m in patch2.messages)


def test_hooks_disabled_skips_pre_turn(monkeypatch):
    fake = FakeAgentBridgeClient()
    fake.script_final({"approved": False, "feedback": "x"})
    _hs, ts, _graph = _svc_with_fake_bridge(monkeypatch, fake)
    scope = make_turn_scope(
        session_id="s",
        hooks_enabled=False,
        bridges=BridgesConfig(
            pre_turn=BridgeBinding(
                enabled=True, canvas_id="qa-prep", on_reject="abort_turn"
            )
        ),
    )
    with bind_turn_scope(scope):
        _patch, abort = ts._run_pre_turn_bridge(
            scope=scope, user_text="hi", patch=BeforeTurnPatch()
        )
        assert abort is None
        assert fake.calls == []


def test_stop_active_bridge_invokes_client_stop(monkeypatch):
    fake = FakeAgentBridgeClient()
    import harness.turn_scope as scope_mod
    import harness.clients as clients

    monkeypatch.setattr(clients, "get_agent_bridge", lambda: fake)
    # stop_active_bridge imports get_agent_bridge lazily from clients
    tok = bind_turn_bridge_runtime(TurnBridgeRuntime())
    try:
        stop_active_bridge()
        assert fake.stopped is True
    finally:
        reset_turn_bridge_runtime(tok)
