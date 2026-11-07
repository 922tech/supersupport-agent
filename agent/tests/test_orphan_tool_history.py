"""Orphan tool rows must not become illegal ToolMessages for the provider."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from harness.context import ContextManager
from harness.repos.history import HistoryMessage
from harness.session import HarnessSession


class _Shim:
    _history_to_message = staticmethod(ContextManager._history_to_message)
    _groups_to_messages = ContextManager._groups_to_messages


def _call_groups(groups):
    return _Shim()._groups_to_messages(groups, stub_tools=True)


def test_rows_from_tool_trail_emits_assistant_tool_calls_before_tools() -> None:
    rows = HarnessSession.rows_from_tool_trail(
        "hi",
        [
            {
                "name": "list_mcp_tools",
                "call_id": "call_1",
                "arguments": {"server": "x"},
                "content": '{"ok": true}',
            }
        ],
        "done",
        interrupted=False,
    )
    assert [r.role for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1].tool_calls_json
    calls = json.loads(rows[1].tool_calls_json)
    assert calls[0]["id"] == "call_1"
    assert calls[0]["name"] == "list_mcp_tools"
    assert rows[2].tool_call_id == "call_1"
    assert rows[2].tool_name == "list_mcp_tools"
    assert rows[3].content == "done"


def test_rows_from_tool_trail_generates_call_id_when_missing() -> None:
    rows = HarnessSession.rows_from_tool_trail(
        "hi",
        [{"name": "memory_read", "call_id": "", "content": "{}"}],
        "ok",
        interrupted=False,
    )
    calls = json.loads(rows[1].tool_calls_json)
    assert calls[0]["id"]
    assert rows[2].tool_call_id == calls[0]["id"]


def test_groups_to_messages_sanitizes_orphan_tool() -> None:
    groups = [
        [
            HistoryMessage(
                session_id="s",
                turn_index=0,
                role="assistant",
                content="Hello",
                turn_id="t0",
                created_at="",
            ),
            HistoryMessage(
                session_id="s",
                turn_index=1,
                role="tool",
                content='{"ok": false, "error": "Unknown MCP server"}',
                turn_id="t1",
                created_at="",
                tool_name="call_mcp_tool",
                tool_call_id="orphan",
            ),
            HistoryMessage(
                session_id="s",
                turn_index=2,
                role="assistant",
                content="Sure",
                turn_id="t2",
                created_at="",
            ),
        ]
    ]
    out = _call_groups(groups)
    assert not any(isinstance(m, ToolMessage) for m in out)
    assert any(
        isinstance(m, SystemMessage) and "Prior tool result" in str(m.content)
        for m in out
    )
    assert any(isinstance(m, AIMessage) and m.content == "Hello" for m in out)


def test_groups_to_messages_keeps_paired_tool() -> None:
    groups = [
        [
            HistoryMessage(
                session_id="s",
                turn_index=0,
                role="user",
                content="hi",
                turn_id="u0",
                created_at="",
            ),
            HistoryMessage(
                session_id="s",
                turn_index=1,
                role="assistant",
                content="",
                turn_id="a1",
                created_at="",
                tool_calls_json=json.dumps(
                    [
                        {
                            "id": "call_9",
                            "name": "memory_read",
                            "args": {},
                            "type": "tool_call",
                        }
                    ]
                ),
            ),
            HistoryMessage(
                session_id="s",
                turn_index=2,
                role="tool",
                content="{}",
                turn_id="t2",
                created_at="",
                tool_name="memory_read",
                tool_call_id="call_9",
            ),
            HistoryMessage(
                session_id="s",
                turn_index=3,
                role="assistant",
                content="ok",
                turn_id="a3",
                created_at="",
            ),
        ]
    ]
    out = _call_groups(groups)
    tools = [m for m in out if isinstance(m, ToolMessage)]
    assert len(tools) == 1
    assert tools[0].tool_call_id == "call_9"
    assert isinstance(out[0], HumanMessage)
