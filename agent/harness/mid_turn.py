"""Mid-turn running checkpoints (every N tool rounds / min interval)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from harness.runtime import emit_checkpoint

logger = logging.getLogger(__name__)

PersistFn = Callable[..., dict[str, Any] | None]


@dataclass
class MidTurnCheckpointGate:
    """Counts completed tool rounds and decides when to snapshot."""

    every_n: int = 3
    min_interval_s: float = 60.0
    rounds: int = 0
    last_at: float = field(default_factory=time.monotonic)
    persist: PersistFn | None = None

    def note_successful_tool_round(self) -> bool:
        """Record one finished tools-node round. True → write a running checkpoint."""
        self.rounds += 1
        now = time.monotonic()
        due_n = self.every_n > 0 and (self.rounds % self.every_n == 0)
        due_t = (
            self.min_interval_s > 0
            and (now - self.last_at) >= float(self.min_interval_s)
        )
        if not (due_n or due_t):
            return False
        self.last_at = now
        return True


_gate: ContextVar[MidTurnCheckpointGate | None] = ContextVar(
    "mid_turn_checkpoint_gate", default=None
)


def get_mid_turn_gate() -> MidTurnCheckpointGate | None:
    return _gate.get()


def bind_mid_turn_gate(gate: MidTurnCheckpointGate | None = None) -> Token:
    return _gate.set(gate if gate is not None else MidTurnCheckpointGate())


def reset_mid_turn_gate(token: Token) -> None:
    _gate.reset(token)


def checkpoint_after_successful_tool_round(
    state: dict[str, Any],
    tool_messages: list[Any],
) -> dict[str, Any] | None:
    """Persist + emit a running checkpoint when the gate says it is due."""
    if not tool_messages:
        return None
    gate = get_mid_turn_gate()
    if gate is None:
        return None
    if not gate.note_successful_tool_round():
        return None
    payload: dict[str, Any] | None = None
    if gate.persist is not None:
        try:
            payload = gate.persist(
                state, tool_messages, tool_rounds=int(gate.rounds)
            )
        except Exception:  # noqa: BLE001
            logger.exception("mid-turn running checkpoint failed")
            return None
    if payload:
        emit_checkpoint(dict(payload))
    return payload
