"""Cooperative cancel for an in-flight text turn (process-local).

One active turn per session_id. ``POST .../turn/stop`` sets the event; the
graph checks between LLM chunks / agent steps and raises ``TurnCancelled``.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.Lock()
_registry: dict[str, threading.Event] = {}


class TurnCancelled(Exception):
    """Raised when a stop was requested for the active session turn."""

    def __init__(self, session_id: str = "") -> None:
        sid = (session_id or "").strip()
        if not sid:
            try:
                from harness.turn_scope import active_session_id

                sid = (active_session_id() or "").strip()
            except Exception:  # noqa: BLE001
                sid = ""
        self.session_id = sid
        super().__init__(f"turn cancelled session={self.session_id or '?'}")


def request_turn_stop(session_id: str) -> bool:
    """Signal stop for ``session_id``. True if an in-flight turn was found."""
    sid = (session_id or "").strip()
    if not sid:
        return False
    with _lock:
        ev = _registry.get(sid)
    if ev is None:
        return False
    ev.set()
    return True


def _resolve_sid(session_id: str = "") -> str:
    sid = (session_id or "").strip()
    if sid:
        return sid
    try:
        from harness.turn_scope import active_session_id

        return (active_session_id() or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def is_turn_stop_requested(session_id: str = "") -> bool:
    sid = _resolve_sid(session_id)
    if not sid:
        return False
    with _lock:
        ev = _registry.get(sid)
    return bool(ev is not None and ev.is_set())


def raise_if_turn_cancelled(session_id: str = "") -> None:
    sid = _resolve_sid(session_id)
    if sid and is_turn_stop_requested(sid):
        raise TurnCancelled(sid)


@contextmanager
def bind_turn_cancel(session_id: str) -> Iterator[threading.Event]:
    """Register a cancel event for this session for the duration of the turn."""
    sid = (session_id or "").strip()
    ev = threading.Event()
    if not sid:
        yield ev
        return
    with _lock:
        _registry[sid] = ev
    try:
        yield ev
    finally:
        with _lock:
            if _registry.get(sid) is ev:
                del _registry[sid]
