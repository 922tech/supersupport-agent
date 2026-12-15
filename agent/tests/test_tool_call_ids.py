from harness.tool_call_ids import normalize_tool_call_id, normalize_tool_calls


def test_normalize_leaves_short_id():
    assert normalize_tool_call_id("call_abc123") == "call_abc123"


def test_normalize_collapses_repeated_id():
    unit = "call_QimIzrIc55bhRyjDd0uUX2vq"
    poisoned = unit * 26
    assert len(poisoned) == 754
    assert normalize_tool_call_id(poisoned) == unit
    assert len(normalize_tool_call_id(poisoned)) <= 64


def test_normalize_tool_calls_dict():
    unit = "call_x"
    calls = [{"id": unit * 20, "name": "list_mcp_tools", "args": {}}]
    out = normalize_tool_calls(calls)
    assert out[0]["id"] == unit
    assert out[0]["name"] == "list_mcp_tools"


def test_normalize_empty():
    assert normalize_tool_call_id("") == ""
    assert normalize_tool_call_id(None) == ""
    assert normalize_tool_calls([]) == []
