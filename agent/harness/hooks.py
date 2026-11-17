"""Turn boundary hooks — soft before/after callbacks that may patch context.

Keep these light: tutoring/interview workflows can plug in later. Failures in
hooks are logged and must not fail the user turn.
"""

from __future__ import annotations

import logging
from abc import ABC
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Sequence

if TYPE_CHECKING:
    from harness.turn import TurnResult

logger = logging.getLogger(__name__)

HookRole = Literal["system", "user", "assistant"]


@dataclass
class TurnHookArgs:
    """Inputs visible to a hook at the turn boundary."""

    session_id: str
    user_id: str
    user_text: str


@dataclass(frozen=True)
class HookMessage:
    """Ephemeral message a before-hook may insert into LLM context."""

    role: HookRole
    content: str


@dataclass
class BeforeTurnPatch:
    """Optional context tweaks applied for this turn only.

    Empty / None fields mean "leave as-is". Nothing here is persisted to
    history — it only shapes the in-flight LLM prompt.
    """

    user_text: str | None = None
    """Replace the user utterance seen by the agent when set."""

    system_append: str = ""
    """Extra text appended to the F0 system prompt for this turn."""

    assistant_append: str = ""
    """Extra assistant text injected as an AIMessage before the roof."""

    messages: list[HookMessage] = field(default_factory=list)
    """Extra messages inserted after floors / before assistant_append + roof."""


_active_patch: ContextVar[BeforeTurnPatch | None] = ContextVar(
    "turn_hook_patch", default=None
)


def get_active_patch() -> BeforeTurnPatch | None:
    return _active_patch.get()


def bind_active_patch(patch: BeforeTurnPatch | None) -> Token:
    return _active_patch.set(patch)


def reset_active_patch(token: Token) -> None:
    _active_patch.reset(token)


def hook_messages_to_lc(messages: Sequence[HookMessage]):
    """Convert hook messages to LangChain chat messages (lazy import)."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    out = []
    for msg in messages:
        content = (msg.content or "").strip()
        if not content:
            continue
        role = (msg.role or "system").strip().lower()
        if role in ("user", "human"):
            out.append(HumanMessage(content=content))
        elif role in ("assistant", "ai"):
            out.append(AIMessage(content=content))  # type: ignore
        else:
            out.append(SystemMessage(content=content))  # type: ignore
    return out


class TurnHooks(ABC):
    """Override ``before_turn`` / ``after_turn``; default is no-op."""

    def before_turn(self, args: TurnHookArgs) -> BeforeTurnPatch | None:
        """Run before the agent graph. Return a patch or ``None``."""
        return None

    def after_turn(self, args: TurnHookArgs, result: TurnResult) -> None:
        """Run after the turn finishes (including HITL pause)."""
        return None


class NoopTurnHooks(TurnHooks):
    """Explicit no-op hooks (default)."""


class CompositeTurnHooks(TurnHooks):
    """Run hooks in order; patches merge (later wins for user_text)."""

    def __init__(self, hooks: Sequence[TurnHooks] | None = None) -> None:
        self._hooks = list(hooks or [])

    def before_turn(self, args: TurnHookArgs) -> BeforeTurnPatch | None:
        user_text: str | None = None
        system_parts: list[str] = []
        assistant_parts: list[str] = []
        messages: list[HookMessage] = []
        any_patch = False
        for hook in self._hooks:
            try:
                patch = hook.before_turn(args)
            except Exception:  # noqa: BLE001
                logger.exception("before_turn hook failed: %s", type(hook).__name__)
                continue
            if patch is None:
                continue
            any_patch = True
            if patch.user_text is not None:
                user_text = patch.user_text
            if (patch.system_append or "").strip():
                system_parts.append(patch.system_append.strip())
            if (patch.assistant_append or "").strip():
                assistant_parts.append(patch.assistant_append.strip())
            if patch.messages:
                messages.extend(patch.messages)
        if not any_patch:
            return None
        return BeforeTurnPatch(
            user_text=user_text,
            system_append="\n\n".join(system_parts),
            assistant_append="\n\n".join(assistant_parts),
            messages=messages,
        )

    def after_turn(self, args: TurnHookArgs, result: TurnResult) -> None:
        for hook in self._hooks:
            try:
                hook.after_turn(args, result)
            except Exception:  # noqa: BLE001
                logger.exception("after_turn hook failed: %s", type(hook).__name__)


def run_before_turn(hooks: TurnHooks, args: TurnHookArgs) -> BeforeTurnPatch:
    try:
        patch = hooks.before_turn(args)
    except Exception:  # noqa: BLE001
        logger.exception("before_turn failed")
        return BeforeTurnPatch()
    return patch or BeforeTurnPatch()


def run_after_turn(hooks: TurnHooks, args: TurnHookArgs, result: TurnResult) -> None:
    try:
        hooks.after_turn(args, result)
    except Exception:  # noqa: BLE001
        logger.exception("after_turn failed")
