from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

# Current session for tool calls (set by TurnService per request)
current_session_id: ContextVar[str] = ContextVar("current_session_id", default="")

# Optional per-turn status callback (short user-facing wait lines)
StatusEmitter = Callable[[str], None]
status_emitter: ContextVar[StatusEmitter | None] = ContextVar(
    "status_emitter", default=None
)


def emit_status(text: str) -> None:
    """Push a short interactive wait line to the current turn's UI (if any)."""
    msg = (text or "").strip()
    if not msg:
        return
    # Keep voice-UI friendly: one short sentence.
    if len(msg) > 120:
        msg = msg[:117].rstrip() + "…"
    fn = status_emitter.get()
    if fn is not None:
        try:
            fn(msg)
        except Exception:  # noqa: BLE001
            pass
