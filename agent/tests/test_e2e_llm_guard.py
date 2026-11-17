"""Unit tests for e2e mock-LLM guard + trajectory matcher (no live LLM)."""

from __future__ import annotations

import sys
from pathlib import Path

_E2E = Path(__file__).resolve().parents[1] / "tests" / "e2e"
if str(_E2E) not in sys.path:
    sys.path.insert(0, str(_E2E))

from support.llm_guard import (
    assert_real_llm_not_mock,
    looks_like_mock_reply,
    openrouter_base_looks_like_mock,
    resolve_openrouter_base_url,
)
from support.scenario import ExpectTrajectory, match_trajectory


def test_mock_reply_fingerprint():
    assert looks_like_mock_reply("ok turn 11")
    assert looks_like_mock_reply("OK turn 1")
    assert not looks_like_mock_reply("Your ticket is T-REAL-42")


def test_openrouter_mock_url():
    assert openrouter_base_looks_like_mock("http://127.0.0.1:18080/v1")
    assert openrouter_base_looks_like_mock("http://localhost:18080/v1")
    assert not openrouter_base_looks_like_mock("https://openrouter.ai/api/v1")


def test_assert_real_catches_mock_base():
    try:
        assert_real_llm_not_mock(openrouter_base_url="http://127.0.0.1:18080/v1")
        assert False, "expected AssertionError"
    except AssertionError as exc:
        assert "mock" in str(exc).lower()


def test_assert_real_catches_mock_reply():
    try:
        assert_real_llm_not_mock(reply="ok turn 3")
        assert False, "expected AssertionError"
    except AssertionError as exc:
        assert "mock" in str(exc).lower()


def test_match_trajectory_required_and_order():
    tools = [
        {"name": "ledger_get", "args": {"keys": "ticket"}},
        {"name": "call_mcp_tool", "args": {}},
    ]
    ok = match_trajectory(
        tools,
        ExpectTrajectory(
            required_tools=["ledger_get", "call_mcp_tool"],
            order=["ledger_get", "call_mcp_tool"],
        ),
    )
    assert ok == []
    bad = match_trajectory(
        tools,
        ExpectTrajectory(required_tools=["ledger_set"], forbidden_tools=["call_mcp_tool"]),
    )
    assert any("missing" in r for r in bad)
    assert any("forbidden" in r for r in bad)


def test_resolve_openrouter_base_url_reads_something():
    # In this repo agent/.env usually sets OPENROUTER_BASE_URL.
    got = resolve_openrouter_base_url()
    assert isinstance(got, str)
