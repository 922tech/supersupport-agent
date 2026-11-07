from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from harness.config import Settings, get_io_executor, get_settings
from harness.prompts import SYSTEM_PROMPT
from harness.repos.history import HistoryMessage, HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository
from harness.state import AgentState, ContextFloors
from harness.token_budget import TokenBudget

def _with_mcp_servers_block(prompt: str, servers: dict[str, str] | None) -> str:
    """Append stable MCP server names to F0 (URLs stay out of the prompt)."""
    names = sorted({str(k).strip() for k in dict(servers or {}) if str(k).strip()})
    base = (prompt or "").rstrip()
    if not names:
        return base
    lines = ["", "MCP servers (do not invent server names):"]
    lines.extend(f"- {name}" for name in names)
    lines.append(
        "Call list_mcp_tools(server) then call_mcp_tool(server, tool_name, arguments_json)."
    )
    return base + chr(10) + chr(10).join(lines)


class ContextManager:
    """Owns session context: load modules into AgentState, budget, build LLM messages.

    Floor order (prefix-cache friendly), sent first → last:
      F0 system prompt → F1 USER.md/AGENT.md → F3 start msgs → F4 compress note →
      F5 middle+tail msgs (tool outputs as stubs) → F6 LTM+datetime → roof user_text
    Tool schemas (F2) stay on the API tools= channel, not in this list.
    """

    def __init__(
        self,
        history: HistoryRepository,
        memory: SessionMemoryRepository,
        ltm: LongTermMemoryRepository | None = None,
        settings: Settings | None = None,
        checkpoint_repo: Any | None = None,
        system_prompt: str | None = None,
        session_loader: Any | None = None,
    ) -> None:
        self._history = history
        self._memory = memory
        self._ltm = ltm
        self._settings = settings or get_settings()
        self._checkpoint = checkpoint_repo
        self._session_loader = session_loader
        self._system_prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
        # Structured groups for the last build (not put on LangGraph state).
        self._groups: dict[
            str, tuple[list[list[HistoryMessage]], list[list[HistoryMessage]], list[list[HistoryMessage]]]
        ] = {}

    def build(
        self,
        session_id: str,
        user_text: str,
        *,
        user_id: str = "",
        system_prompt: str | None = None,
    ) -> ContextFloors:
        """Assemble floor modules for AgentState (partial update)."""
        s = self._settings
        tb = TokenBudget
        user_id = (user_id or s.ltm_user_id or "").strip()

        prev_was_compressed = False
        if self._checkpoint is not None:
            try:
                snap = self._checkpoint.get_latest(session_id)
                if snap is not None:
                    prev_was_compressed = bool(snap.get("was_compressed"))
            except Exception:  # noqa: BLE001
                pass

        def _hist():
            return self._history.list_session(session_id)

        def _user_md():
            return self._memory.read(session_id, "user", user_id=user_id)

        def _agent_md():
            return self._memory.read(session_id, "agent", user_id=user_id)

        def _ltm():
            if self._ltm is None:
                return ""
            return self._ltm.fetch(session_id, user_text, user_id=user_id)

        pool = get_io_executor()
        f_hist = pool.submit(_hist)
        f_user = pool.submit(_user_md)
        f_agent = pool.submit(_agent_md)
        f_ltm = pool.submit(_ltm)
        msgs = f_hist.result()
        user_raw = f_user.result()
        agent_raw = f_agent.result()
        ltm_raw = f_ltm.result()

        cfg = self._session_loader(session_id) if self._session_loader else None
        prompt = (
            system_prompt
            if system_prompt is not None
            else (
                (cfg.system_prompt if cfg and cfg.system_prompt else None)
                or self._system_prompt
            )
        )
        servers = dict(cfg.mcp_servers) if cfg else {}
        prompt = _with_mcp_servers_block(prompt, servers)
        system = tb.truncate_to(prompt, s.budget_system)
        user_md = tb.truncate_to(user_raw, s.budget_user_md)
        agent_md = tb.truncate_to(agent_raw, s.budget_agent_md)
        ltm = tb.truncate_to(ltm_raw, s.budget_ltm)

        # Window on user-anchored groups so tool rows stay with their turn.
        groups = self._as_turn_groups(msgs)
        start_g = groups[: s.start_n]
        rest_g = groups[s.start_n :]
        tail_g = rest_g[-s.tail_n :] if rest_g else []
        middle_g = rest_g[: -s.tail_n] if len(rest_g) > s.tail_n else []
        if len(middle_g) > s.middle_n:
            dropped = middle_g[: -s.middle_n]
            middle_g = middle_g[-s.middle_n :]
            compressed = tb.truncate_to(
                self._compress_groups(dropped), s.budget_compressed
            )
        else:
            compressed = ""

        start_turns = tb.truncate_to(
            self._fmt_groups(start_g), s.budget_start_turns
        )
        middle_turns = tb.truncate_to(
            self._fmt_groups(middle_g), s.budget_middle_turns
        )
        tail_turns = tb.truncate_to(self._fmt_groups(tail_g), s.budget_tail_turns)
        datetime_line = datetime.now(timezone.utc).strftime(
            "at %Y-%m-%d %H:%M %Z"
        )

        def used() -> int:
            return sum(
                tb.estimate(x)
                for x in (
                    system,
                    user_md,
                    agent_md,
                    ltm,
                    start_turns,
                    compressed,
                    middle_turns,
                    tail_turns,
                    datetime_line,
                )
            )

        if used() > s.budget_total:
            middle_turns = ""
            middle_g = []
        if used() > s.budget_total:
            compressed = ""
        if used() > s.budget_total:
            start_turns = ""
            start_g = []

        self._groups[session_id] = (start_g, middle_g, tail_g)
        was_compressed = bool((compressed or "").strip()) or prev_was_compressed

        floors: ContextFloors = {
            "system": system,
            "user_md": user_md,
            "agent_md": agent_md,
            "ltm": ltm,
            "start_turns": start_turns,
            "compressed": compressed,
            "middle_turns": middle_turns,
            "tail_turns": tail_turns,
            "datetime_line": datetime_line,
            "was_compressed": was_compressed,
        }
        return floors

    def to_voice_instructions(
        self,
        session_id: str,
        user_text: str = "",
        *,
        user_id: str = "",
        max_chars: int | None = None,
        include_roof: bool = False,
        system_prompt: str | None = None,
    ) -> str:
        """Same floors as turn; string form for Realtime/LiveKit instructions."""
        floors = self.build(
            session_id,
            user_text,
            user_id=user_id,
            system_prompt=system_prompt,
        )
        state: AgentState = {
            **floors,
            "session_id": session_id,
            "user_text": user_text,
        }
        messages = self.to_llm_messages(state)
        if not include_roof and messages and isinstance(messages[-1], HumanMessage):
            # live session already has the current user utterance in chat_ctx
            messages = messages[:-1]
        text = self._messages_to_instruction_text(messages)
        if max_chars is not None and len(text) > max_chars:
            text = text[: max_chars - 20].rstrip() + "\n…[truncated]"
        return text

    @staticmethod
    def _messages_to_instruction_text(messages: list[BaseMessage]) -> str:
        parts: list[str] = []
        for m in messages:
            body = m.content if isinstance(m.content, str) else str(m.content)
            if isinstance(m, SystemMessage):
                parts.append(body)
            elif isinstance(m, HumanMessage):
                parts.append(f"USER: {body}")
            elif isinstance(m, AIMessage):
                if getattr(m, "tool_calls", None):
                    parts.append(f"ASSISTANT_TOOLS: {m.tool_calls}")
                if body:
                    parts.append(f"ASSISTANT: {body}")
            elif isinstance(m, ToolMessage):
                parts.append(f"TOOL: {body}")  # already stubbed by to_llm_messages
            else:
                parts.append(body)
        return "\n\n".join(p for p in parts if p and str(p).strip())

    def to_llm_messages(self, state: AgentState) -> list[BaseMessage]:
        """F0 → F1 → F3 → F4 → F5 → F6 → roof (prefix-stable left, volatile right)."""
        out: list[BaseMessage] = []
        session_id = state.get("session_id") or ""

        # F0 — stable system
        out.append(SystemMessage(content=state.get("system") or self._system_prompt))

        # F1 — session memory only (no LTM / history / datetime)
        user_md = (state.get("user_md") or "").strip()
        agent_md = (state.get("agent_md") or "").strip()
        mem_parts = [
            "[USER.md]\n"
            + (
                user_md
                if user_md
                else "(empty — save durable user facts with memory_edit target=user; persists across chats)"
            ),
            "[AGENT.md]\n"
            + (
                agent_md
                if agent_md
                else "(empty — save session notes with memory_edit target=agent)"
            ),
        ]
        out.append(SystemMessage(content="\n\n".join(mem_parts)))

        start_g, middle_g, tail_g = self._groups.get(
            session_id, ([], [], [])
        )

        # F3 — start turns as real messages
        out.extend(self._groups_to_messages(start_g, stub_tools=True))

        # F4 — compressed middle note
        compressed = (state.get("compressed") or "").strip()
        if compressed:
            out.append(
                SystemMessage(content="[Compressed middle]\n" + compressed)
            )

        # F5 — middle + tail (tool outputs as refs only)
        out.extend(self._groups_to_messages(middle_g, stub_tools=True))
        out.extend(self._groups_to_messages(tail_g, stub_tools=True))

        # F6 — volatile per-turn (after history so stable prefix can cache)
        volatile: list[str] = []
        ltm = (state.get("ltm") or "").strip()
        if ltm:
            volatile.append("[Long-term memory]\n" + ltm)
        datetime_line = (state.get("datetime_line") or "").strip()
        if datetime_line:
            volatile.append(datetime_line)
        if volatile:
            out.append(SystemMessage(content="\n\n".join(volatile)))

        # Roof — current user
        out.append(HumanMessage(content=state.get("user_text") or ""))
        return out

    def _groups_to_messages(
        self, groups: list[list[HistoryMessage]], *, stub_tools: bool
    ) -> list[BaseMessage]:
        """Convert history groups → LC messages; drop/repair orphan tool rows.

        A ``ToolMessage`` is only emitted when an open assistant ``tool_calls``
        id matches. Orphans (e.g. old Live trail writes) become a short system
        note so providers never see illegal tool-role messages.
        """
        out: list[BaseMessage] = []
        pending_ids: set[str] = set()
        for group in groups or []:
            for m in group:
                msg = self._history_to_message(m, stub_tools=stub_tools)
                if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    out.append(msg)
                    pending_ids = set()
                    for tc in msg.tool_calls or []:
                        if isinstance(tc, dict):
                            tid = str(tc.get("id") or "").strip()
                        else:
                            tid = str(getattr(tc, "id", "") or "").strip()
                        if tid:
                            pending_ids.add(tid)
                    continue
                if isinstance(msg, ToolMessage):
                    tid = str(getattr(msg, "tool_call_id", "") or "").strip()
                    if tid and tid in pending_ids:
                        out.append(msg)
                        pending_ids.discard(tid)
                        continue
                    # Orphan tool result — keep signal as text, not ToolMessage.
                    name = getattr(msg, "name", None) or (m.tool_name or "tool")
                    body = msg.content if isinstance(msg.content, str) else str(msg.content)
                    out.append(
                        SystemMessage(
                            content=(
                                f"[Prior tool result name={name} "
                                f"call_id={tid or m.turn_id or '?'}]\n{body}"
                            )
                        )
                    )
                    continue
                # Plain user / assistant / system — clear open tool_calls so a
                # later orphan cannot attach to a stale id set.
                if isinstance(msg, (HumanMessage, AIMessage)):
                    pending_ids.clear()
                out.append(msg)
        return out

    @staticmethod
    def _history_to_message(
        m: HistoryMessage, *, stub_tools: bool
    ) -> BaseMessage:
        role = (m.role or "").lower()
        if role == "user":
            return HumanMessage(content=m.content or "")
        if role == "tool":
            stub = (
                f"Tool result ref={m.turn_id} name={m.tool_name or 'tool'} "
                "(use search_session with query ref=<id> to retrieve full output)."
            )
            content = stub if stub_tools else (m.content or "")
            return ToolMessage(
                content=content,
                tool_call_id=m.tool_call_id or m.turn_id or "unknown",
                name=m.tool_name or None,
            )
        # assistant (possibly with tool_calls)
        tool_calls: list[dict[str, Any]] = []
        if m.tool_calls_json:
            try:
                raw = json.loads(m.tool_calls_json)
                if isinstance(raw, list):
                    tool_calls = raw
            except Exception:  # noqa: BLE001
                tool_calls = []
        if tool_calls:
            return AIMessage(content=m.content or "", tool_calls=tool_calls)
        return AIMessage(content=m.content or "")

    @staticmethod
    def _as_turn_groups(msgs: list[HistoryMessage]) -> list[list[HistoryMessage]]:
        """Group chronologically: each user message starts a group until the next user."""
        groups: list[list[HistoryMessage]] = []
        cur: list[HistoryMessage] = []
        for m in msgs:
            if m.role == "user":
                if cur:
                    groups.append(cur)
                cur = [m]
            else:
                if not cur:
                    cur = [m]
                else:
                    cur.append(m)
        if cur:
            groups.append(cur)
        return groups

    @staticmethod
    def _fmt_groups(groups: list[list[HistoryMessage]]) -> str:
        lines: list[str] = []
        for group in groups:
            for m in group:
                if m.role == "tool":
                    lines.append(
                        f"TOOL({m.tool_name or '?'} ref={m.turn_id}): {m.content}"
                    )
                elif m.role == "assistant" and m.tool_calls_json:
                    lines.append(f"ASSISTANT_TOOLS: {m.tool_calls_json}")
                    if m.content:
                        lines.append(f"ASSISTANT: {m.content}")
                else:
                    lines.append(f"{m.role.upper()}: {m.content}")
        return "\n".join(lines)

    @staticmethod
    def _compress_groups(groups: list[list[HistoryMessage]]) -> str:
        # Compression text from spoken user/assistant only (not full tool bodies).
        lines: list[str] = []
        for group in groups:
            for m in group:
                if m.role in ("user", "assistant") and not m.tool_calls_json:
                    lines.append(f"{m.role.upper()}: {m.content}")
                elif m.role == "assistant" and m.tool_calls_json:
                    lines.append(
                        f"ASSISTANT: (called tools) {m.content}".strip()
                    )
                elif m.role == "tool":
                    lines.append(
                        f"TOOL({m.tool_name or '?'}): ref={m.turn_id}"
                    )
        return "\n".join(lines)[:2000]
