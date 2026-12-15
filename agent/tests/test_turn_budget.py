"""Turn-budget system note formatting + agent inject."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from harness.prompts import (
    TURN_BUDGET_NOTE_LAST,
    format_turn_budget_note,
    turn_budget_parts,
)


def test_format_turn_budget_note_mid():
    note = format_turn_budget_note(current=2, max_llm_calls=25)
    assert note is not None
    assert "[Turn budget]" in note
    assert "LLM call 2 of 25" in note
    assert "(23 left after this)" in note
    assert "do not burn remaining calls" in note


def test_format_turn_budget_note_low():
    note, allow = turn_budget_parts(current=24, max_llm_calls=25)
    assert allow is True
    assert note is not None
    assert "LLM call 24 of 25" in note
    assert "(1 left after this)" in note
    assert "Only one LLM call remains" in note


def test_format_turn_budget_note_last():
    note, allow = turn_budget_parts(current=25, max_llm_calls=25)
    assert allow is False
    assert note is not None
    assert "FINAL LLM call 25 of 25" in note
    assert "Tools are disabled" in note
    assert note.startswith(TURN_BUDGET_NOTE_LAST.split("{", 1)[0])


def test_format_turn_budget_note_uncapped():
    assert format_turn_budget_note(current=1, max_llm_calls=0) is None
    assert format_turn_budget_note(current=0, max_llm_calls=10) is None
    assert turn_budget_parts(current=1, max_llm_calls=0) == (None, True)


def test_agent_node_appends_budget_note(monkeypatch):
    from harness.graph import SupportAgentGraph
    from harness.turn_scope import TurnScope, bind_turn_scope

    class _FakeCtx:
        def to_llm_messages(self, state):
            return [HumanMessage(content=state.get("user_text") or "hi")]

        def build(self, *a, **k):
            return {}

    class _Tts:
        def flush(self):
            return None

        def cancel(self):
            return None

        def feed(self, _delta):
            return None

    g = SupportAgentGraph.__new__(SupportAgentGraph)
    g._context = _FakeCtx()
    g._tools = []
    g._llm = None
    g._llm_factory = None

    captured: dict = {}

    def _stream(lc_messages, config=None, *, allow_tools=True):
        captured["messages"] = list(lc_messages)
        captured["allow_tools"] = allow_tools
        return AIMessage(content="ok"), True, _Tts()

    g._stream_llm = _stream  # type: ignore[method-assign]

    monkeypatch.setattr(
        "harness.graph.raise_if_turn_cancelled", lambda *a, **k: None
    )
    monkeypatch.setattr("harness.graph.record_turn_context", lambda *a, **k: None)
    monkeypatch.setattr("harness.graph.record_and_emit_usage", lambda **k: None)
    monkeypatch.setattr("harness.graph.emit_status", lambda *a, **k: None)
    monkeypatch.setattr("harness.graph.emit_token_clear", lambda *a, **k: None)

    with bind_turn_scope(TurnScope(session_id="s", user_id="u", max_llm_calls=3)):
        # 2 prior AIMessages => LLM call 3 of 3 => final, tools off
        out = SupportAgentGraph._agent_node(
            g,
            {
                "session_id": "s",
                "user_text": "hello",
                "user_id": "u",
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "1", "name": "x", "args": {}}],
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "2", "name": "y", "args": {}}],
                    ),
                ],
                "judge_feedback": "",
                "previous_draft": "",
            },
            config={"recursion_limit": 6},
        )

    notes = [
        m.content
        for m in captured["messages"]
        if isinstance(m, SystemMessage) and "[Turn budget]" in str(m.content)
    ]
    assert len(notes) == 1
    assert "FINAL LLM call 3 of 3" in notes[0]
    assert captured["allow_tools"] is False
    assert out["messages"] == [AIMessage(content="ok")]
