"""Turn config snapshot for traces: clip system_prompt, redact secrets."""

from __future__ import annotations

from harness.llm import TurnLlmConfig
from harness.turn_scope import make_turn_scope


def test_for_trace_clips_system_prompt_and_redacts_secrets():
    scope = make_turn_scope(
        session_id="s1",
        user_id="u1",
        system_prompt="ABCDEFGHIJKLMNOP",
        max_llm_calls=5,
        hooks_enabled=True,
        mcp_headers={"Authorization": "Bearer secret-token"},
        llm=TurnLlmConfig(
            model="openai/gpt-4o",
            base_url="https://openrouter.ai/api/v1",
            secret="sk-secret-value",
            temperature=0.2,
        ),
    )
    snap = scope.for_trace()
    assert snap["system_prompt"] == "ABCDEFGHIJ"
    assert len(snap["system_prompt"]) == 10
    assert snap["max_llm_calls"] == 5
    assert snap["hooks_enabled"] is True
    assert snap["mcp_headers"] == {"Authorization": "[redacted]"}
    assert snap["llm"]["secret"] == "[redacted]"
    assert snap["llm"]["model"] == "openai/gpt-4o"


def test_turn_config_for_trace_reads_bound_scope():
    from harness.observability import turn_config_for_trace
    from harness.turn_scope import bind_turn_scope

    scope = make_turn_scope(
        session_id="s2",
        system_prompt="0123456789EXTRA",
    )
    assert turn_config_for_trace() == {}
    with bind_turn_scope(scope):
        snap = turn_config_for_trace()
        assert snap["system_prompt"] == "0123456789"
        assert snap["system_prompt"] != "0123456789EXTRA"
