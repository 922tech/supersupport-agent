"""Turn boundary hooks — before/after soft patches."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from harness.context import ContextManager
from harness.hooks import (
    BeforeTurnPatch,
    CompositeTurnHooks,
    HookMessage,
    TurnHookArgs,
    TurnHooks,
    bind_active_patch,
    get_active_patch,
    reset_active_patch,
    run_after_turn,
    run_before_turn,
)
from harness.turn import TurnResult


class _Rewrite(TurnHooks):
    def before_turn(self, args: TurnHookArgs) -> BeforeTurnPatch | None:
        return BeforeTurnPatch(
            user_text=args.user_text + " [patched]",
            system_append="SYS-EXTRA",
            assistant_append="Ask one clarifying question.",
            messages=[
                HookMessage(role="system", content="Tutor mode: stay brief."),
                HookMessage(role="user", content="(prior coach cue)"),
            ],
        )


class _After(TurnHooks):
    def __init__(self) -> None:
        self.seen: list[str] = []

    def after_turn(self, args: TurnHookArgs, result: TurnResult) -> None:
        self.seen.append(result.reply)


def test_before_turn_patch_fields():
    patch = run_before_turn(_Rewrite(), TurnHookArgs("s", "u", "hello"))
    assert patch.user_text == "hello [patched]"
    assert patch.system_append == "SYS-EXTRA"
    assert "clarifying" in patch.assistant_append
    assert len(patch.messages) == 2
    assert patch.messages[0].role == "system"


def test_composite_merges_and_after_runs():
    after = _After()
    hooks = CompositeTurnHooks([_Rewrite(), after])
    args = TurnHookArgs("s", "u", "hi")
    patch = hooks.before_turn(args)
    assert patch is not None
    assert patch.user_text == "hi [patched]"
    assert "SYS-EXTRA" in patch.system_append
    hooks.after_turn(args, TurnResult(reply="ok", session_id="s"))
    assert after.seen == ["ok"]


def test_hook_failure_is_soft():
    class _Boom(TurnHooks):
        def before_turn(self, args: TurnHookArgs) -> BeforeTurnPatch | None:
            raise RuntimeError("boom")

        def after_turn(self, args: TurnHookArgs, result: TurnResult) -> None:
            raise RuntimeError("boom2")

    patch = run_before_turn(_Boom(), TurnHookArgs("s", "u", "x"))
    assert patch.user_text is None
    run_after_turn(_Boom(), TurnHookArgs("s", "u", "x"), TurnResult(reply="", session_id="s"))


def test_active_patch_contextvar():
    tok = bind_active_patch(BeforeTurnPatch(system_append="A"))
    try:
        assert get_active_patch() is not None
        assert get_active_patch().system_append == "A"
    finally:
        reset_active_patch(tok)
    assert get_active_patch() is None


def test_hook_messages_inserted_before_roof():
    from tests.fakes import InMemoryHistoryRepository, InMemorySessionMemory

    cm = ContextManager(
        history=InMemoryHistoryRepository(),
        memory=InMemorySessionMemory(),
        system_prompt="BASE",
    )
    tok = bind_active_patch(
        BeforeTurnPatch(
            assistant_append="Be a tutor.",
            messages=[HookMessage(role="system", content="HINT")],
        )
    )
    try:
        msgs = cm.to_llm_messages(
            {
                "session_id": "s",
                "system": "BASE",
                "user_md": "",
                "agent_md": "",
                "ltm": "",
                "compressed": "",
                "datetime_line": "",
                "user_text": "roof ask",
            }
        )
    finally:
        reset_active_patch(tok)

    assert isinstance(msgs[-1], HumanMessage)
    assert msgs[-1].content == "roof ask"
    # … HINT system, assistant_append, then roof
    from langchain_core.messages import AIMessage

    assert isinstance(msgs[-2], AIMessage)
    assert "Be a tutor" in str(msgs[-2].content)
    assert isinstance(msgs[-3], SystemMessage)
    assert "HINT" in str(msgs[-3].content)
