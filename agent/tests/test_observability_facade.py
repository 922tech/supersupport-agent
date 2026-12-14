"""Facade tests — exclusive TRACING_BACKEND."""

from __future__ import annotations

from harness.observability import (
    _merge_configs,
    observe_turn,
    record_turn_context,
    set_turn_output,
    tracing_backend,
    tracing_enabled,
)


def test_merge_configs_combines_callbacks_and_metadata():
    merged = _merge_configs(
        [
            {"callbacks": ["a"], "metadata": {"x": 1}, "run_name": "r1"},
            {"callbacks": ["b"], "metadata": {"y": 2}, "run_name": "r2"},
            {},
        ]
    )
    assert merged["callbacks"] == ["a", "b"]
    assert merged["metadata"] == {"x": 1, "y": 2}
    assert merged["run_name"] == "r2"


def test_observe_turn_noop_when_backend_off(monkeypatch):
    monkeypatch.setenv("TRACING_BACKEND", "off")
    assert tracing_backend() == "off"
    assert tracing_enabled() is False
    with observe_turn(session_id="s", user_text="hi") as cfg:
        assert cfg == {}
    record_turn_context({"user_md": "x"})
    set_turn_output({}, reply="bye")


def test_tracing_backend_phoenix_without_key_disabled(monkeypatch):
    monkeypatch.setenv("TRACING_BACKEND", "phoenix")
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    monkeypatch.delenv("PHOENIX_ENABLED", raising=False)
    assert tracing_backend() == "phoenix"
    assert tracing_enabled() is False


def test_tracing_backend_langfuse_without_keys_disabled(monkeypatch):
    monkeypatch.setenv("TRACING_BACKEND", "langfuse")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tracing_backend() == "langfuse"
    assert tracing_enabled() is False
