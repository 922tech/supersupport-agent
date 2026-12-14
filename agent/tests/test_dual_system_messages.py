"""Harness SystemMessage then caller persona SystemMessage."""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import SystemMessage

from harness.context import ContextManager, _compose_system_floors, _harness_system_prompt
from harness.token_budget import TokenBudget
from harness.config import get_settings


class _Dummy:
    pass


def test_compose_prefers_harness_under_budget():
    settings = get_settings()
    # tiny budget forces caller shrink
    tiny = SimpleNamespace(
        harness_system_prompt="HARNESS_RULES",
        budget_system=8,
    )
    harness, caller = _compose_system_floors(
        caller_prompt="CALLER_PERSONA " * 20,
        servers={},
        settings=tiny,  # type: ignore[arg-type]
    )
    assert harness.startswith("HARNESS")
    assert TokenBudget.estimate(harness) <= 8
    assert TokenBudget.estimate(harness) + TokenBudget.estimate(caller) <= 8


def test_to_llm_messages_emits_two_system_messages(monkeypatch):
    # Minimal ContextManager without OS deps for to_llm_messages only.
    cm = ContextManager.__new__(ContextManager)
    cm._settings = get_settings()
    cm._system_prompt = _harness_system_prompt(cm._settings)
    cm._groups = {}
    cm._turn_groups = {}

    state = {
        "system": "HARNESS_TOP",
        "system_caller": "CALLER_SECOND",
        "session_id": "s1",
        "user_text": "hi",
        "user_md": "",
        "agent_md": "",
        "start_turns": "",
        "compressed": "",
        "middle_turns": "",
        "tail_turns": "",
        "ltm": "",
        "datetime_line": "",
    }
    msgs = cm.to_llm_messages(state)  # type: ignore[arg-type]
    systems = [m for m in msgs if isinstance(m, SystemMessage)]
    assert len(systems) >= 2
    assert systems[0].content == "HARNESS_TOP"
    assert systems[1].content == "CALLER_SECOND"
