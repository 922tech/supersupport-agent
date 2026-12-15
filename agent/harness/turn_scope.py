"""Per-turn policy scope: identity + approval_mode + MCP allowlist."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from harness.bridge import BridgesConfig
from harness.llm import TurnLlmConfig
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


def normalize_bound_mcp_tools(
    value: Mapping[str, Any] | None,
) -> dict[str, tuple[str, ...]]:
    """Per-turn MCP tools to bind into the LLM tools= channel.

    Shape: ``{server: [tool, ...]}`` only. Omit / null / ``{}`` → none bound.
    ``"all"`` / ``"*"`` are rejected — binding must be an explicit name list.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            "bound_mcp_tools must be a dict of server→[tool names], or omitted"
        )
    out: dict[str, tuple[str, ...]] = {}
    for raw_server, raw_tools in value.items():
        server = str(raw_server or "").strip()
        if not server:
            raise ValueError("bound_mcp_tools server names must be non-empty")
        if server == "*":
            raise ValueError('bound_mcp_tools does not support "*"')
        if isinstance(raw_tools, str):
            raise ValueError(
                f'bound_mcp_tools[{server!r}] must be a list of tool names '
                f'(not a string; "all" is not allowed for binding)'
            )
        if not isinstance(raw_tools, (list, tuple)):
            raise ValueError(
                f"bound_mcp_tools[{server!r}] must be a list of tool names"
            )
        names: list[str] = []
        seen: set[str] = set()
        for item in raw_tools:
            tool = str(item or "").strip()
            if not tool:
                raise ValueError(
                    f"bound_mcp_tools[{server!r}] tool names must be non-empty strings"
                )
            if tool == MCP_TOOLS_ALL:
                raise ValueError(
                    f'bound_mcp_tools[{server!r}] cannot include "all"; '
                    "list concrete tool names"
                )
            if tool not in seen:
                seen.add(tool)
                names.append(tool)
        if not names:
            raise ValueError(
                f"bound_mcp_tools[{server!r}] must list at least one tool name"
            )
        out[server] = tuple(names)
    return out


def bound_mcp_tools_as_jsonable(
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
    # server → tool names to expose as native LLM tools (F2 / tools=)
    bound_mcp_tools: dict[str, tuple[str, ...]] = field(default_factory=dict)
    mcp_headers: dict[str, str] = field(default_factory=dict)
    # Session MCP name→URL map for this turn (from session config).
    mcp_servers: dict[str, str] = field(default_factory=dict)
    # From session config: memory_edit + USER/AGENT.md injection.
    memory_enabled: bool = True
    # From session config: LTM fetch + enqueue.
    ltm_enabled: bool = True
    # Resolved external reasoning bindings for this turn (inactive = no-op).
    bridges: BridgesConfig = field(default_factory=BridgesConfig)
    # When False, skip before/after turn hooks (and pre_turn bridge).
    hooks_enabled: bool = True
    # ReAct recursion_limit for this turn; None → resolve from session/server.
    max_llm_calls: int | None = None
    # Ephemeral OpenAI-compatible model override for this turn (secret not persisted).
    llm: TurnLlmConfig | None = None
    # Caller persona / product system prompt for this turn (second SystemMessage).
    system_prompt: str = ""

    def normalized(self) -> TurnScope:
        return TurnScope(
            session_id=(self.session_id or "").strip(),
            user_id=(self.user_id or "").strip(),
            approval_mode=normalize_approval_mode(self.approval_mode),
            locale=normalize_locale(self.locale),
            mcp_tools=normalize_mcp_tools(self.mcp_tools),
            bound_mcp_tools=normalize_bound_mcp_tools(self.bound_mcp_tools),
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
            bridges=BridgesConfig.from_mapping(self.bridges),
            hooks_enabled=bool(self.hooks_enabled),
            max_llm_calls=self.max_llm_calls,
            llm=(
                None
                if self.llm is None
                else TurnLlmConfig.from_mapping(self.llm)
            ),
            system_prompt=(self.system_prompt or "").strip(),
        )

    def for_trace(self) -> dict[str, Any]:
        """Incoming turn config for observability (secrets redacted; system_prompt clipped)."""
        sp = self.system_prompt or ""
        llm_payload: dict[str, Any] | None = None
        if self.llm is not None:
            raw = self.llm.model_dump(exclude_none=True)
            if "secret" in raw and raw["secret"] is not None:
                raw["secret"] = "[redacted]"
            llm_payload = raw
        return {
            "approval_mode": str(self.approval_mode),
            "locale": self.locale or "",
            "mcp_tools": mcp_tools_as_jsonable(self.mcp_tools),
            "bound_mcp_tools": bound_mcp_tools_as_jsonable(self.bound_mcp_tools),
            "mcp_servers": dict(self.mcp_servers or {}),
            "mcp_headers": {
                str(k): "[redacted]" for k in dict(self.mcp_headers or {})
            },
            "memory_enabled": bool(self.memory_enabled),
            "ltm_enabled": bool(self.ltm_enabled),
            "bridges": self.bridges.to_dict(),
            "hooks_enabled": bool(self.hooks_enabled),
            "max_llm_calls": self.max_llm_calls,
            "llm": llm_payload,
            "system_prompt": sp[:10],
        }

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
            if MCP_TOOLS_ALL in allowed or tool in allowed:
                return True
        else:
            # wildcard
            star = self.mcp_tools.get("*")
            if star is not None and (MCP_TOOLS_ALL in star or tool in star):
                return True
        # Bound native tools are always callable this turn.
        if srv and srv in self.bound_mcp_tools:
            return tool in self.bound_mcp_tools[srv]
        return False




@dataclass
class BridgeHistoryEntry:
    """Opted-in bridge final to flush once at commit_turn."""

    content: str
    phase: str = "post_draft"
    round: int = 1


@dataclass
class TurnBridgeRuntime:
    """Mutable per-turn bridge scratch (TurnScope itself is frozen)."""

    history_rows: list[BridgeHistoryEntry] = field(default_factory=list)
    bridge_handle: Any | None = None
    floors: dict[str, Any] | None = None
    context_prepared: bool = False
    pre_turn_ran: bool = False
    aborted: bool = False


current_turn_bridge_runtime: ContextVar[TurnBridgeRuntime | None] = ContextVar(
    "current_turn_bridge_runtime", default=None
)


def get_turn_bridge_runtime() -> TurnBridgeRuntime | None:
    return current_turn_bridge_runtime.get()


def bind_turn_bridge_runtime(runtime: TurnBridgeRuntime | None) -> Token:
    return current_turn_bridge_runtime.set(runtime)


def reset_turn_bridge_runtime(token: Token) -> None:
    current_turn_bridge_runtime.reset(token)


def append_bridge_history(
    content: str,
    *,
    phase: str = "post_draft",
    round: int = 1,
) -> None:
    """Append an opted-in bridge history row for later commit_turn flush."""
    text_c = (content or "").strip()
    if not text_c:
        return
    rt = current_turn_bridge_runtime.get()
    if rt is None:
        return
    rt.history_rows.append(
        BridgeHistoryEntry(content=text_c, phase=phase, round=int(round or 1))
    )


def set_bridge_handle(handle: Any | None) -> None:
    rt = current_turn_bridge_runtime.get()
    if rt is None:
        return
    rt.bridge_handle = handle


def clear_bridge_handle() -> None:
    rt = current_turn_bridge_runtime.get()
    if rt is None:
        return
    rt.bridge_handle = None


def stop_active_bridge() -> None:
    """Abort in-flight canvas child if any (local stop / stub)."""
    from harness.clients import get_agent_bridge

    rt = current_turn_bridge_runtime.get()
    handle = None if rt is None else rt.bridge_handle
    try:
        get_agent_bridge().stop(handle)
    except Exception:  # noqa: BLE001
        logger = __import__("logging").getLogger(__name__)
        logger.exception("stop_active_bridge failed")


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

def active_bound_mcp_tools() -> dict[str, tuple[str, ...]]:
    scope = current_turn_scope.get()
    if scope is None:
        return {}
    return dict(scope.normalized().bound_mcp_tools)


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
    bound_mcp_tools: Mapping[str, Any] | None = None,
    mcp_headers: Mapping[str, str] | None = None,
    mcp_servers: Mapping[str, str] | None = None,
    memory_enabled: bool = True,
    ltm_enabled: bool = True,
    bridges: BridgesConfig | Mapping[str, Any] | None = None,
    hooks_enabled: bool = True,
    max_llm_calls: int | None = None,
    llm: TurnLlmConfig | Mapping[str, Any] | None = None,
    system_prompt: str | None = None,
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
        bound_mcp_tools=normalize_bound_mcp_tools(bound_mcp_tools),
        mcp_headers=dict(mcp_headers or {}),
        mcp_servers=dict(mcp_servers or {}),
        memory_enabled=bool(memory_enabled),
        ltm_enabled=bool(ltm_enabled),
        bridges=BridgesConfig.from_mapping(bridges),
        hooks_enabled=bool(hooks_enabled),
        max_llm_calls=max_llm_calls,
        llm=TurnLlmConfig.from_mapping(llm),
        system_prompt=(system_prompt or "").strip(),
    ).normalized()


@contextmanager
def bind_turn_scope(scope: TurnScope) -> Iterator[TurnScope]:
    """Bind TurnScope for this task; also mirrors session/user onto legacy ContextVars."""
    scope = scope.normalized()
    runtime = TurnBridgeRuntime()
    tokens: list[tuple[ContextVar, Token]] = [
        (current_turn_scope, current_turn_scope.set(scope)),
        (current_turn_bridge_runtime, current_turn_bridge_runtime.set(runtime)),
        (current_session_id, current_session_id.set(scope.session_id)),
        (current_user_id, current_user_id.set(scope.user_id)),
    ]
    try:
        yield scope
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)
