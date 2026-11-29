"""Mid-turn running checkpoints every N tool rounds."""

from __future__ import annotations

import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from harness.enums import CheckpointStatus, StreamEventType
from harness.mid_turn import (
    MidTurnCheckpointGate,
    bind_mid_turn_gate,
    checkpoint_after_successful_tool_round,
    reset_mid_turn_gate,
)
from harness.session import HarnessSession
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
    NullLtmRepository,
)


def _session() -> HarnessSession:
    return HarnessSession(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        ltm=NullLtmRepository(),
        checkpoint=InMemoryCheckpointRepository(),
        session_configs=InMemorySessionConfigRepository(),
    )


def test_stream_event_type_checkpoint():
    assert StreamEventType.CHECKPOINT == "checkpoint"
    assert CheckpointStatus.RUNNING == "running"


def test_gate_fires_every_three_rounds():
    gate = MidTurnCheckpointGate(every_n=3, min_interval_s=10_000)
    assert gate.note_successful_tool_round() is False  # 1
    assert gate.note_successful_tool_round() is False  # 2
    assert gate.note_successful_tool_round() is True  # 3
    assert gate.note_successful_tool_round() is False  # 4
    assert gate.note_successful_tool_round() is False  # 5
    assert gate.note_successful_tool_round() is True  # 6


def test_gate_fires_on_min_interval():
    gate = MidTurnCheckpointGate(every_n=99, min_interval_s=0.05)
    gate.last_at = time.monotonic() - 1.0
    assert gate.note_successful_tool_round() is True


def test_append_running_checkpoint_and_emit():
    hs = _session()
    hs.create_session(session_id="mid-1", system_prompt="hi")
    events: list[dict] = []

    def persist(state, tool_messages, *, tool_rounds: int = 0):
        msgs = list(state.get("messages") or []) + list(tool_messages or [])
        return hs.append_running_checkpoint(
            "mid-1",
            user_id="u",
            user_text="go",
            turn_out=dict(state),
            messages=msgs,
            tool_rounds=tool_rounds,
        )

    gate = MidTurnCheckpointGate(
        every_n=2, min_interval_s=10_000, persist=persist
    )
    from harness.runtime import checkpoint_emitter

    tok = checkpoint_emitter.set(lambda p: events.append(p))
    gtok = bind_mid_turn_gate(gate)
    try:
        state = {
            "session_id": "mid-1",
            "user_id": "u",
            "user_text": "go",
            "messages": [HumanMessage(content="go"), AIMessage(content="", tool_calls=[])],
            "system": "hi",
        }
        tm = [ToolMessage(content='{"ok":true}', tool_call_id="c1", name="ledger_get")]
        assert checkpoint_after_successful_tool_round(state, tm) is None  # round 1
        out = checkpoint_after_successful_tool_round(state, tm)  # round 2
        assert out is not None
        assert out["status"] == str(CheckpointStatus.RUNNING)
        assert out["tool_rounds"] == 2
        assert events and events[-1]["tool_rounds"] == 2
        latest = hs.checkpoint.get_latest("mid-1")
        assert latest is not None
        assert latest["status"] == str(CheckpointStatus.RUNNING)
    finally:
        reset_mid_turn_gate(gtok)
        checkpoint_emitter.reset(tok)


def test_new_turn_supersedes_running():
    hs = _session()
    hs.create_session(session_id="mid-2", system_prompt="hi")
    hs.append_running_checkpoint(
        "mid-2",
        user_id="u",
        user_text="go",
        turn_out={"system": "hi"},
        messages=[HumanMessage(content="go")],
        tool_rounds=3,
    )
    assert hs.checkpoint.get_latest("mid-2")["status"] == str(CheckpointStatus.RUNNING)
    assert hs.supersede_if_pending("mid-2") is True
    assert hs.checkpoint.get_latest("mid-2")["status"] == str(
        CheckpointStatus.SUPERSEDED
    )
