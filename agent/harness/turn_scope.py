"""Per-turn policy scope: identity + approval_mode (not stream emitters)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Iterator

from harness.config import get_settings
from harness.enums import ApprovalMode
from harness.i18n import normalize_locale
from harness.runtime import current_session_id, current_user_id


def normalize_approval_mode(value: ApprovalMode | str | None) -> ApprovalMode:
    if isinstance(value, ApprovalMode):
        return value
    mode = (value or "").strip().lower()
    if mode == ApprovalMode.AUTO:
        return ApprovalMode.AUTO
    return ApprovalMode.CONFIRM


@dataclass(frozen=True)
class TurnScope:
    """Explicit turn policy. Prefer this over new policy ContextVars."""

    session_id: str = ""
    user_id: str = ""
    approval_mode: ApprovalMode = ApprovalMode.CONFIRM
    locale: str = "en"

    def normalized(self) -> TurnScope:
        return TurnScope(
            session_id=(self.session_id or "").strip(),
            user_id=(self.user_id or "").strip(),
            approval_mode=normalize_approval_mode(self.approval_mode),
            locale=normalize_locale(self.locale),
        )


# Single ambient bridge for LangChain @tool / deep call sites that cannot take TurnScope.
# Prefer passing TurnScope explicitly into handle / invoke_tool when possible.
current_turn_scope: ContextVar[TurnScope | None] = ContextVar(
    "current_turn_scope", default=None
)


def get_turn_scope() -> TurnScope | None:
    return current_turn_scope.get()


def active_session_id() -> str:
    scope = current_turn_scope.get()
    if scope is not None and scope.session_id:
        return scope.session_id
    return (current_session_id.get() or "").strip()


def active_user_id() -> str:
    scope = current_turn_scope.get()
    if scope is not None and scope.user_id:
        return scope.user_id
    uid = (current_user_id.get() or "").strip()
    if uid:
        return uid
    return (get_settings().ltm_user_id or "").strip()


def active_approval_mode() -> ApprovalMode:
    scope = current_turn_scope.get()
    if scope is not None:
        return normalize_approval_mode(scope.approval_mode)
    return normalize_approval_mode(get_settings().approval_mode)


def make_turn_scope(
    *,
    session_id: str = "",
    user_id: str = "",
    approval_mode: ApprovalMode | str | None = None,
    locale: str | None = None,
) -> TurnScope:
    settings = get_settings()
    mode = (
        approval_mode if approval_mode is not None else settings.approval_mode
    )
    uid = (user_id or "").strip() or (settings.ltm_user_id or "").strip()
    return TurnScope(
        session_id=(session_id or "").strip(),
        user_id=uid,
        approval_mode=normalize_approval_mode(mode),
        locale=normalize_locale(locale),
    ).normalized()


@contextmanager
def bind_turn_scope(scope: TurnScope) -> Iterator[TurnScope]:
    """Bind TurnScope for this task; also mirrors session/user onto legacy ContextVars."""
    scope = scope.normalized()
    tokens: list[tuple[ContextVar, Token]] = [
        (current_turn_scope, current_turn_scope.set(scope)),
        (current_session_id, current_session_id.set(scope.session_id)),
        (current_user_id, current_user_id.set(scope.user_id)),
    ]
    try:
        yield scope
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)
