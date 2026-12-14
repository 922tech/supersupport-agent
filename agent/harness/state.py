"""Unified AgentState: graph state + OpenSearch checkpoint projection.

Floors are ``ContextFloors``; ``AgentState`` inherits them. Ephemeral agent
scratchpad (todos/plans cleared each turn) is deferred — not AGENT.md.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict, get_type_hints
from uuid import uuid4

from langgraph.graph.message import add_messages

from harness.enums import MCP_TOOLS_ALL, ApprovalMode, CheckpointStatus


class ContextFloors(TypedDict, total=False):
    """F0–F6 context modules (prefix-cache order). Built by ContextManager."""

    system: str  # harness guardrails / tools (first SystemMessage)
    system_caller: str  # API/persona system prompt (second SystemMessage)
    user_md: str
    agent_md: str

    start_turns: str
    compressed: str
    compressed_through: int
    middle_turns: str

    was_compressed: bool
    
    tail_turns: str
    ltm: str
    datetime_line: str


# Derived from ContextFloors — do not hand-maintain a parallel list.
CONTEXT_FLOOR_KEYS: tuple[str, ...] = tuple(get_type_hints(ContextFloors).keys())

class AgentState(ContextFloors, total=False):
    """Graph state = ContextFloors + turn I/O + HITL + working messages.

    Runtime-only: ``messages``.
    Durable projection: ``checkpoint_doc`` / ``floors_of``.
    """

    # Turn I/O
    session_id: str
    user_id: str
    user_text: str
    reply: str
    approval_mode: str  # ApprovalMode value

    # External/post-draft revise hints (agent-visible via System note)
    judge_feedback: str
    previous_draft: str
    bridge_round: int
    bridge_continue: bool
    # Last background workflow-run id for this turn (empty if jit).
    bridge_workflow_run_id: str

    # HITL
    status: str  # CheckpointStatus value
    confirmation_id: str
    pending: dict  # PendingConfirmation.to_dict()
    mcp_tools: dict  # per-turn {server: [tools]|["all"]}; {"*":["all"]} = unrestricted
    mcp_auth: bool  # headers were present; resume must re-send sealed creds

    # Resume blob for OS; graph uses ``messages``
    messages_json: str
    turn_index: int
    # Mid-turn running checkpoint counter (also on checkpoint docs).
    tool_rounds: int

    # Working ReAct trail
    messages: Annotated[list, add_messages]


def floors_of(state: ContextFloors | AgentState | dict[str, Any]) -> ContextFloors:
    """Context floor modules only."""
    raw = dict(state)
    out: dict[str, Any] = {}
    for k in CONTEXT_FLOOR_KEYS:
        if k in raw:
            out[k] = raw[k]
    return out  # type: ignore[return-value]


def merge_floors(
    state: AgentState | dict[str, Any],
    floors: ContextFloors | dict[str, Any],
) -> AgentState:
    """Apply ContextManager.build output onto state."""
    out: dict[str, Any] = dict(state)
    floor_raw = dict(floors)
    for k in CONTEXT_FLOOR_KEYS:
        if k in floor_raw:
            out[k] = floor_raw[k]
    return out  # type: ignore[return-value]


def checkpoint_doc(
    state: AgentState | dict[str, Any],
    *,
    checkpoint_id: str | None = None,
    updated_at: str | None = None,
    turn_index: int | None = None,
    status: CheckpointStatus | str | None = None,
) -> dict[str, Any]:
    """Project AgentState → OpenSearch checkpoint document."""
    cid = checkpoint_id or str(uuid4())
    ts = updated_at or datetime.now(timezone.utc).isoformat()
    st = status if status is not None else state.get("status")
    if st is None or st == "":
        st = CheckpointStatus.COMPLETE
    st = str(st)

    doc: dict[str, Any] = {
        "checkpoint_id": cid,
        "updated_at": ts,
        "session_id": (state.get("session_id") or ""),
        "user_id": (state.get("user_id") or ""),
        "user_text": (state.get("user_text") or ""),
        "reply": (state.get("reply") or ""),
        "approval_mode": (state.get("approval_mode") or ApprovalMode.CONFIRM),
        "status": st,
        "confirmation_id": (state.get("confirmation_id") or ""),
        "pending": state.get("pending") or {},
        "mcp_tools": (
            state.get("mcp_tools")
            if isinstance(state.get("mcp_tools"), dict)
            else {"*": [MCP_TOOLS_ALL]}
        ),
        # Never persist secrets — only whether resume must re-supply sealed creds.
        "mcp_auth": bool(state.get("mcp_auth")),
        "messages_json": (state.get("messages_json") or ""),
        "turn_index": int(
            turn_index if turn_index is not None else (state.get("turn_index") or 0)
        ),
        "was_compressed": bool(state.get("was_compressed")),
    }
    if "tool_rounds" in state and state.get("tool_rounds") is not None:
        try:
            doc["tool_rounds"] = int(state.get("tool_rounds") or 0)
        except (TypeError, ValueError):
            doc["tool_rounds"] = 0
    wid = state.get("bridge_workflow_run_id")
    if wid is not None and str(wid).strip():
        doc["bridge_workflow_run_id"] = str(wid).strip()
    through = state.get("compressed_through")
    try:
        doc["compressed_through"] = (
            int(through) if through is not None and through != "" else -1
        )
    except (TypeError, ValueError):
        doc["compressed_through"] = -1
    for k in CONTEXT_FLOOR_KEYS:
        if k in ("was_compressed", "compressed_through"):
            continue
        doc[k] = state.get(k) or ""
    # Defense in depth: never leak turn-scoped secrets into OpenSearch.
    for secret_key in (
        "mcp_headers",
        "mcp_credentials",
        "mcp_key_alias",
        "headers",
        "credentials",
    ):
        doc.pop(secret_key, None)
    return doc
