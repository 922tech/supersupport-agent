"""Per-turn policy scope: identity + approval_mode + MCP allowlist."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from harness.config import get_settings
from harness.enums import MCP_TOOLS_ALL, ApprovalMode
from harness.i18n import normalize_locale
from harness.runtime import current_session_id, current_user_id


def normalize_approval_mode(value: ApprovalMode | str | None) -> ApprovalMode:
    if isinstance(value, ApprovalMode):
        return value
    mode = (value or "").strip().lower()
    if mode == ApprovalMode.AUTO:
        return ApprovalMode.AUTO
    return ApprovalMode.CONFIRM


def normalize_mcp_tools(
    value: Mapping[str, Any] | str | None,
) -> dict[str, tuple[str, ...]]:
    """Per-call MCP allowlist: server → tool names (or ``all``).

    Only these shapes (everything else raises ``ValueError``):
      - ``None`` or ``"all"`` → unrestricted ``{"*": ("all",)}``
      - ``{}`` → no MCP tools this turn
      - ``{"server": "all"}`` → every tool on that server
      - ``{"server": ["tool_a", "tool_b"]}`` → those tools only
      - ``{"*": "all"}`` → unrestricted (internal / checkpoint form)

    Values may be list or tuple internally. Not accepted: flat top-level lists, bare tool-name strings, ``"all"`` inside a list,
    empty server keys, non-dict/non-all values.
    """
    if value is None:
        return {"*": (MCP_TOOLS_ALL,)}
    if isinstance(value, str):
        if value.strip() != MCP_TOOLS_ALL:
            raise ValueError('mcp_tools string form must be "all"')
        return {"*": (MCP_TOOLS_ALL,)}
    if not isinstance(value, Mapping):
        raise ValueError(
            'mcp_tools must be a dict of server→tools, "all", or omitted'
        )
    if not value:
        return {}

    out: dict[str, tuple[str, ...]] = {}
    for raw_server, raw_tools in value.items():
        server = str(raw_server).strip()
        if not server:
            raise ValueError("mcp_tools server names must be non-empty")

        if isinstance(raw_tools, str):
            if raw_tools.strip() != MCP_TOOLS_ALL:
                raise ValueError(
                    f'mcp_tools[{server!r}] string value must be "all"'
                )
            out[server] = (MCP_TOOLS_ALL,)
            continue

        if isinstance(raw_tools, (list, tuple)):
            tools = [str(x).strip() for x in raw_tools]
            if any(not t for t in tools):
                raise ValueError(
                    f"mcp_tools[{server!r}] tool names must be non-empty strings"
                )
            if any(t == MCP_TOOLS_ALL for t in tools):
                if tools == [MCP_TOOLS_ALL]:
                    out[server] = (MCP_TOOLS_ALL,)
                    continue
                raise ValueError(
                    f'mcp_tools[{server!r}] use "all" as the value, '
                    "not inside a list"
                )
            seen: set[str] = set()
            ordered: list[str] = []
            for tname in tools:
                if tname not in seen:
                    seen.add(tname)
                    ordered.append(tname)
            out[server] = tuple(ordered)
            continue

        raise ValueError(
            f'mcp_tools[{server!r}] must be "all" or a list of tool names'
        )

    if "*" in out and out["*"] != (MCP_TOOLS_ALL,):
        raise ValueError('mcp_tools["*"] is only valid as "all"')
    if "*" in out and len(out) > 1:
        raise ValueError('mcp_tools["*"] cannot be combined with other servers')
    return out


def mcp_tools_as_jsonable(
    tools: Mapping[str, tuple[str, ...]] | None,
) -> dict[str, list[str]]:
    return {k: list(v) for k, v in dict(tools or {}).items()}


@dataclass(frozen=True)
class TurnScope:
    """Explicit turn policy. Prefer this over new policy ContextVars."""

    session_id: str = ""
    user_id: str = ""
    approval_mode: ApprovalMode = ApprovalMode.CONFIRM
    locale: str = "en"
    # server → allowed tool names (or ("all",)); "*" = any server
    mcp_tools: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"*": (MCP_TOOLS_ALL,)}
    )
    mcp_headers: dict[str, str] = field(default_factory=dict)
    # Session MCP name→URL map for this turn (from session config).
    mcp_servers: dict[str, str] = field(default_factory=dict)
    # From session config: memory_edit + USER/AGENT.md injection.
    memory_enabled: bool = True
    # From session config: LTM fetch + enqueue.
    ltm_enabled: bool = True

    def normalized(self) -> TurnScope:
        return TurnScope(
            session_id=(self.session_id or "").strip(),
            user_id=(self.user_id or "").strip(),
            approval_mode=normalize_approval_mode(self.approval_mode),
            locale=normalize_locale(self.locale),
            mcp_tools=normalize_mcp_tools(self.mcp_tools),
            mcp_headers={
                str(k).strip(): str(v)
                for k, v in dict(self.mcp_headers or {}).items()
                if str(k).strip() and v is not None
            },
            mcp_servers={
                str(k).strip(): str(v).strip().rstrip("/")
                for k, v in dict(self.mcp_servers or {}).items()
                if str(k).strip() and str(v).strip()
            },
            memory_enabled=bool(self.memory_enabled),
            ltm_enabled=bool(self.ltm_enabled),
        )

    def allows_all_mcp_tools(self) -> bool:
        star = self.mcp_tools.get("*")
        if star is None:
            return False
        return MCP_TOOLS_ALL in star and set(self.mcp_tools.keys()) <= {"*"}

    def allowed_map_for_error(self) -> dict[str, list[str]]:
        return mcp_tools_as_jsonable(self.mcp_tools)

    def allows_mcp_tool(self, server: str, tool_name: str) -> bool:
        tool = (tool_name or "").strip()
        if not tool:
            return False
        srv = (server or "").strip()
        # exact server entry
        if srv and srv in self.mcp_tools:
            allowed = self.mcp_tools[srv]
            return MCP_TOOLS_ALL in allowed or tool in allowed
        # wildcard
        star = self.mcp_tools.get("*")
        if star is not None:
            return MCP_TOOLS_ALL in star or tool in star
        return False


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
    return (current_user_id.get() or "").strip()


def active_approval_mode() -> ApprovalMode:
    scope = current_turn_scope.get()
    if scope is not None:
        return normalize_approval_mode(scope.approval_mode)
    return normalize_approval_mode(get_settings().approval_mode)


def active_mcp_tools() -> dict[str, tuple[str, ...]]:
    scope = current_turn_scope.get()
    if scope is not None:
        return dict(scope.normalized().mcp_tools)
    return {"*": (MCP_TOOLS_ALL,)}


def mcp_tool_allowed(server: str, tool_name: str) -> bool:
    scope = current_turn_scope.get()
    if scope is None:
        return True
    return scope.allows_mcp_tool(server, tool_name)


def active_mcp_headers() -> dict[str, str]:
    scope = current_turn_scope.get()
    if scope is None:
        return {}
    return dict(scope.mcp_headers)


def active_mcp_servers() -> dict[str, str]:
    scope = current_turn_scope.get()
    if scope is None:
        return {}
    return dict(scope.mcp_servers)


def make_turn_scope(
    *,
    session_id: str = "",
    user_id: str = "",
    approval_mode: ApprovalMode | str | None = None,
    locale: str | None = None,
    mcp_tools: Mapping[str, Any] | str | None = None,
    mcp_headers: Mapping[str, str] | None = None,
    mcp_servers: Mapping[str, str] | None = None,
    memory_enabled: bool = True,
    ltm_enabled: bool = True,
) -> TurnScope:
    settings = get_settings()
    mode = (
        approval_mode if approval_mode is not None else settings.approval_mode
    )
    uid = (user_id or "").strip()
    return TurnScope(
        session_id=(session_id or "").strip(),
        user_id=uid,
        approval_mode=normalize_approval_mode(mode),
        locale=normalize_locale(locale),
        mcp_tools=normalize_mcp_tools(mcp_tools),
        mcp_headers=dict(mcp_headers or {}),
        mcp_servers=dict(mcp_servers or {}),
        memory_enabled=bool(memory_enabled),
        ltm_enabled=bool(ltm_enabled),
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
