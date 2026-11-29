"""Per-turn LLM usage + context-window fill (display, not billing).

API input/output tokens come from OpenRouter/OpenAI ``usage`` on stream chunks
when ``stream_usage=True``. Context fill uses tiktoken against ``budget_total``.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from harness.config import get_settings
from harness.token_budget import TokenBudget


@dataclass
class UsageSnapshot:
    input_tokens: int = 0
    output_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.input_tokens) + int(self.output_tokens)

    @property
    def fill(self) -> float:
        budget = int(self.context_budget or 0)
        if budget <= 0:
            return 0.0
        return min(1.0, float(self.context_used) / float(budget))

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "total_tokens": int(self.total_tokens),
            "context_used": int(self.context_used),
            "context_budget": int(self.context_budget),
            "fill": round(self.fill, 4),
        }


@dataclass
class TurnUsageMeter:
    """Accumulates API usage across ReAct rounds in one turn."""

    input_tokens: int = 0
    output_tokens: int = 0
    context_used: int = 0
    context_budget: int = field(
        default_factory=lambda: int(get_settings().budget_total)
    )

    def add_api_usage(self, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens += max(0, int(input_tokens or 0))
        self.output_tokens += max(0, int(output_tokens or 0))

    def set_context(self, used: int, budget: int | None = None) -> None:
        self.context_used = max(0, int(used or 0))
        if budget is not None:
            self.context_budget = max(1, int(budget))

    def snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            context_used=self.context_used,
            context_budget=self.context_budget,
        )


_turn_usage: ContextVar[TurnUsageMeter | None] = ContextVar(
    "turn_usage_meter", default=None
)


def get_turn_usage() -> TurnUsageMeter | None:
    return _turn_usage.get()


def bind_turn_usage(meter: TurnUsageMeter | None = None) -> Token:
    return _turn_usage.set(meter if meter is not None else TurnUsageMeter())


def reset_turn_usage(token: Token) -> None:
    _turn_usage.reset(token)


def parse_usage_from_message(msg: Any) -> tuple[int, int]:
    """Return (input_tokens, output_tokens) from a LangChain message/chunk."""
    if msg is None:
        return 0, 0

    meta = getattr(msg, "usage_metadata", None)
    if isinstance(meta, dict):
        inp = meta.get("input_tokens")
        out = meta.get("output_tokens")
        if inp is None and out is None:
            # some shapes use prompt/completion
            inp = meta.get("prompt_tokens") or meta.get("input")
            out = meta.get("completion_tokens") or meta.get("output")
        if inp is not None or out is not None:
            return int(inp or 0), int(out or 0)
    # UsageMetadata object
    if meta is not None and not isinstance(meta, dict):
        inp = getattr(meta, "input_tokens", None)
        out = getattr(meta, "output_tokens", None)
        if inp is not None or out is not None:
            return int(inp or 0), int(out or 0)

    rm = getattr(msg, "response_metadata", None) or {}
    if isinstance(rm, dict):
        tu = rm.get("token_usage") or rm.get("usage") or {}
        if isinstance(tu, dict):
            inp = tu.get("prompt_tokens", tu.get("input_tokens", 0))
            out = tu.get("completion_tokens", tu.get("output_tokens", 0))
            return int(inp or 0), int(out or 0)
    return 0, 0


def estimate_message_tokens(messages: list[Any]) -> int:
    """Rough tiktoken size of messages about to be sent (context fill)."""
    total = 0
    for msg in messages or []:
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            total += TokenBudget.estimate(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += TokenBudget.estimate(str(part.get("text") or ""))
                elif isinstance(part, str):
                    total += TokenBudget.estimate(part)
        else:
            # tool_calls etc.
            tcs = getattr(msg, "tool_calls", None) or []
            if tcs:
                total += TokenBudget.estimate(str(tcs))
            elif content is not None:
                total += TokenBudget.estimate(str(content))
    return total


def record_and_emit_usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    context_used: int | None = None,
    context_budget: int | None = None,
) -> UsageSnapshot | None:
    """Update the bound meter and push a usage event to the host."""
    from harness.runtime import emit_usage

    meter = get_turn_usage()
    if meter is None:
        meter = TurnUsageMeter()
        _turn_usage.set(meter)
    if input_tokens or output_tokens:
        meter.add_api_usage(input_tokens=input_tokens, output_tokens=output_tokens)
    if context_used is not None:
        meter.set_context(context_used, context_budget)
    snap = meter.snapshot()
    emit_usage(snap.as_dict())
    return snap
