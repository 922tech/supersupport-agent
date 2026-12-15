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
from harness.compress_templates import CompressTemplates
from harness.hooks import get_active_patch
from harness.context_summarizer import (
    STUB_BODY_CHARS,
    ContextSummarizer,
)
from harness.prompts import SYSTEM_PROMPT
from harness.turn_scope import get_turn_scope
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


def _harness_system_prompt(settings: Settings | None = None) -> str:
    """Harness-owned F0 text: env ``HARNESS_SYSTEM_PROMPT`` or built-in default."""
    s = settings or get_settings()
    text = (getattr(s, "harness_system_prompt", None) or "").strip()
    return text or SYSTEM_PROMPT


def _compose_system_floors(
    *,
    caller_prompt: str,
    servers: dict[str, str] | None,
    settings: Settings,
    system_append: str = "",
) -> tuple[str, str]:
    """Return (harness_system, caller_system) sharing ``budget_system``.

    Harness (guardrails + MCP names) is first and preferred under the budget;
    caller persona is truncated into a reserved remainder.
    """
    tb = TokenBudget
    base = _harness_system_prompt(settings)
    append = (system_append or "").strip()
    if append:
        base = (base or "").rstrip() + "\n\n" + append
    mcp_tail = _with_mcp_servers_block("", servers)
    budget = max(1, int(settings.budget_system))
    caller_raw = (caller_prompt or "").strip()
    reserve = min(max(budget // 3, 128), budget // 2) if caller_raw else 0
    mcp_cost = tb.estimate(mcp_tail) if mcp_tail else 0
    body_budget = max(1, budget - reserve - mcp_cost)
    body = tb.truncate_to(base, body_budget)
    harness = (body.rstrip() + mcp_tail) if mcp_tail else body
    remain = max(0, budget - tb.estimate(harness or ""))
    caller = tb.truncate_to(caller_raw, remain) if caller_raw and remain > 0 else ""
    return harness or "", caller or ""



class ContextManager:
    """Owns session context: load modules into AgentState, budget, build LLM messages.

    Floor order (prefix-cache friendly), sent first → last:
      F0 system prompt → F1 USER.md/AGENT.md → F3 start msgs → F4 compress note →
      F5 middle+tail msgs (tool outputs as stubs) → roof user_text → F6 LTM+datetime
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
        self._system_prompt = (
            _harness_system_prompt(self._settings)
            if system_prompt is None
            else system_prompt
        )
        # Structured groups for the last build (not put on LangGraph state).
        self._groups: dict[
            str,
            tuple[
                list[list[HistoryMessage]],
                list[list[HistoryMessage]],
                list[list[HistoryMessage]],
            ],
        ] = {}
        # Full user-anchored turn groups from the same history load
        # (before budget shed) — used by bridge context packer.
        self._turn_groups: dict[str, list[list[HistoryMessage]]] = {}
        self._summarizer = ContextSummarizer(self._settings)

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
        user_id = (user_id or "").strip()

        snap = None
        if self._checkpoint is not None:
            try:
                snap = self._checkpoint.get_latest(session_id)
            except Exception:  # noqa: BLE001
                snap = None
        prior = self._summarizer.resolve_prior(session_id, snap)
        seen_turn_index = prior.seen_turn_index
        seen_checkpoint_id = prior.seen_checkpoint_id
        prev_was_compressed = prior.was_compressed

        def _hist() -> list[HistoryMessage]:
            return self._history.list_session(session_id, latest=True)[0]

        cfg = self._session_loader(session_id) if self._session_loader else None
        # Prefer live turn scope (set by TurnService) over persisted config.
        memory_on = True
        ltm_on = True
        try:
            from harness.turn_scope import get_turn_scope

            scope = get_turn_scope()
            if scope is not None:
                memory_on = bool(scope.memory_enabled)
                ltm_on = bool(scope.ltm_enabled)
            elif cfg is not None:
                memory_on = bool(cfg.memory_enabled)
                ltm_on = bool(cfg.ltm_enabled)
        except Exception:  # noqa: BLE001
            if cfg is not None:
                memory_on = bool(getattr(cfg, "memory_enabled", True))
                ltm_on = bool(getattr(cfg, "ltm_enabled", True))

        def _user_md():
            if not memory_on:
                return ""
            return self._memory.read(session_id, "user", user_id=user_id)

        def _agent_md():
            if not memory_on:
                return ""
            return self._memory.read(session_id, "agent", user_id=user_id)

        def _ltm():
            if not ltm_on or self._ltm is None:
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
        # Caller persona: explicit build arg → turn scope → session config.
        scope = get_turn_scope()
        scope_prompt = ""
        if scope is not None:
            scope_prompt = (scope.system_prompt or "").strip()
        session_prompt = (
            (cfg.system_prompt or "").strip() if cfg is not None else ""
        )
        if system_prompt is not None:
            caller = (system_prompt or "").strip()
        elif scope_prompt:
            caller = scope_prompt
        else:
            caller = session_prompt

        servers = dict(cfg.mcp_servers) if cfg else {}
        patch = get_active_patch()
        append = ""
        if patch is not None and (patch.system_append or "").strip():
            append = patch.system_append.strip()
        system, system_caller = _compose_system_floors(
            caller_prompt=caller,
            servers=servers,
            settings=s,
            system_append=append,
        )

        user_md = tb.truncate_to(user_raw, s.budget_user_md)
        agent_md = tb.truncate_to(agent_raw, s.budget_agent_md)
        ltm = tb.truncate_to(ltm_raw, s.budget_ltm)

        templates = CompressTemplates()
        policy = ""
        context_window_budget = int(s.context_window_budget)
        if cfg is not None:
            raw_c = getattr(cfg, "compress", None)
            if isinstance(raw_c, CompressTemplates):
                templates = raw_c
            elif isinstance(raw_c, dict):
                templates = CompressTemplates.from_dict(raw_c)
            policy = str(getattr(cfg, "compress_prompt", "") or "").strip()
            try:
                cfg_budget = int(getattr(cfg, "context_window_budget", 0) or 0)
            except (TypeError, ValueError):
                cfg_budget = 0
            if cfg_budget > 0:
                context_window_budget = cfg_budget

        # Window on user-anchored groups so tool rows stay with their turn.
        groups = self._as_turn_groups(msgs)
        self._turn_groups[session_id] = groups
        start_g = groups[: s.start_n]
        rest_g = groups[s.start_n :]
        tail_g = rest_g[-s.tail_n :] if rest_g else []
        middle_g = rest_g[: -s.tail_n] if len(rest_g) > s.tail_n else []

        fold = self._summarizer.fold_middle(
            middle_g,
            context_window_budget=context_window_budget,
            prior=prior,
            templates=templates,
            policy=policy,
            summarize=self._summarize_groups,
            session_id=session_id,
        )
        middle_g = fold.middle_groups
        compressed = fold.compressed
        through = fold.compressed_through

        start_turns = tb.truncate_to(self._fmt_groups(start_g), s.budget_start_turns)
        middle_turns = tb.truncate_to(
            self._fmt_groups(middle_g), context_window_budget
        )
        tail_turns = tb.truncate_to(self._fmt_groups(tail_g), s.budget_tail_turns)
        datetime_line = datetime.now(timezone.utc).strftime("at %Y-%m-%d %H:%M %Z")

        def used() -> int:
            return sum(
                tb.estimate(x)
                for x in (
                    system,
                    user_md,
                    agent_md,
                    ltm,
                    start_turns,
                    self._summarizer.wrapped_for_budget(compressed, templates),
                    middle_turns,
                    tail_turns,
                    datetime_line,
                )
            )

        # Shed middle then start. Never shed compressed (prefix-cache + durability).
        if used() > s.budget_total:
            middle_turns = ""
            middle_g = []
        if used() > s.budget_total:
            start_turns = ""
            start_g = []

        self._groups[session_id] = (start_g, middle_g, tail_g)
        self._summarizer.remember(
            session_id,
            compressed=compressed,
            through=int(through),
            seen_turn_index=seen_turn_index,
            seen_checkpoint_id=seen_checkpoint_id,
        )
        was_compressed = bool((compressed or "").strip()) or prev_was_compressed

        floors: ContextFloors = {
            "system": system,
            "system_caller": system_caller,
            "user_md": user_md,
            "agent_md": agent_md,
            "ltm": ltm,
            "start_turns": start_turns,
            "compressed": compressed,
            "compressed_through": int(through),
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
        if not include_roof and messages:
            # Drop roof HumanMessage; keep trailing F6 (datetime/LTM) if present.
            for i in range(len(messages) - 1, -1, -1):
                if isinstance(messages[i], HumanMessage):
                    messages = messages[:i] + messages[i + 1 :]
                    break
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
        """F0 → F1 → F3 → F4 → F5 → roof → F6 (prefix-stable left, volatile right)."""
        out: list[BaseMessage] = []
        session_id = state.get("session_id") or ""

        # F0 — harness guardrails first, then caller persona (two SystemMessages).
        harness = (state.get("system") or "").strip() or _harness_system_prompt(self._settings)
        out.append(SystemMessage(content=harness))
        caller = (state.get("system_caller") or "").strip()
        if caller:
            out.append(SystemMessage(content=caller))

        # F1 — session memory only (no LTM / history / datetime)
        memory_on = True
        try:
            from harness.turn_scope import get_turn_scope

            scope = get_turn_scope()
            if scope is not None:
                memory_on = bool(scope.memory_enabled)
        except Exception:  # noqa: BLE001
            memory_on = True
        if memory_on:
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

        start_g, middle_g, tail_g = self._groups.get(session_id, ([], [], []))

        # F3 — start turns as real messages
        out.extend(self._groups_to_messages(start_g, stub_tools=True))

        # F4 — compressed middle note (stable between compressions)
        compressed = (state.get("compressed") or "").strip()
        if compressed:
            templates = CompressTemplates()
            try:
                cfg = self._session_loader(session_id) if self._session_loader else None
                if cfg is not None:
                    raw_c = getattr(cfg, "compress", None)
                    if isinstance(raw_c, CompressTemplates):
                        templates = raw_c
                    elif isinstance(raw_c, dict):
                        templates = CompressTemplates.from_dict(raw_c)
            except Exception:  # noqa: BLE001
                templates = CompressTemplates()
            out.append(
                SystemMessage(
                    content=self._summarizer.wrap_handoff(compressed, templates)
                )
            )

        # F5 — middle + tail (tool outputs as refs only)
        out.extend(self._groups_to_messages(middle_g, stub_tools=True))
        out.extend(self._groups_to_messages(tail_g, stub_tools=True))

        # Ephemeral hook inject (this turn only; not persisted to history)
        patch = get_active_patch()
        if patch is not None:
            from harness.hooks import hook_messages_to_lc

            out.extend(hook_messages_to_lc(patch.messages or []))
            assistant_extra = (patch.assistant_append or "").strip()
            if assistant_extra:
                out.append(AIMessage(content=assistant_extra))

        # Roof — current user
        out.append(HumanMessage(content=state.get("user_text") or ""))

        # F6 — volatile trailer after roof so hist+user stay prefix-cacheable
        volatile: list[str] = []
        ltm = (state.get("ltm") or "").strip()
        if ltm:
            volatile.append("[Long-term memory]\n" + ltm)
        datetime_line = (state.get("datetime_line") or "").strip()
        if datetime_line:
            volatile.append(datetime_line)
        if volatile:
            out.append(SystemMessage(content="\n\n".join(volatile)))
        return out


    def structured_turns(self, session_id: str) -> list[list[HistoryMessage]]:
        """Return in-memory turn groups from the last ``build`` for this session.

        Same history pass as floors — no second OpenSearch query.
        """
        sid = (session_id or "").strip()
        if not sid:
            return []
        return list(self._turn_groups.get(sid) or [])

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
                    body = (
                        msg.content
                        if isinstance(msg.content, str)
                        else str(msg.content)
                    )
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
    def _history_to_message(m: HistoryMessage, *, stub_tools: bool) -> BaseMessage:
        role = (m.role or "").lower()
        if role == "user":
            return HumanMessage(content=m.content or "")
        if role == "tool":
            stub = (
                f"Tool result ref={m.turn_id} name={m.tool_name or 'tool'} "
                "(use search_session with query ref=<id> to retrieve full output)."
            )
            content = stub if stub_tools else (m.content or "")
            from harness.tool_call_ids import normalize_tool_call_id, normalize_tool_calls

            return ToolMessage(
                content=content,
                tool_call_id=normalize_tool_call_id(
                    m.tool_call_id or m.turn_id or "unknown"
                )
                or "unknown",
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
            from harness.tool_call_ids import normalize_tool_calls

            return AIMessage(
                content=m.content or "",
                tool_calls=normalize_tool_calls(tool_calls),
            )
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

    # --- compression delegates (logic in ContextSummarizer) ---------------

    @staticmethod
    def _stub_body(
        role: str, content: str, *, turn_id: str, tool_name: str = ""
    ) -> str:
        return ContextSummarizer.stub_body(
            role, content, turn_id=turn_id, tool_name=tool_name
        )

    @staticmethod
    def _extract_groups_text(groups: list[list[HistoryMessage]]) -> str:
        return ContextSummarizer.extract_groups_text(groups)

    @staticmethod
    def _compress_groups(groups: list[list[HistoryMessage]]) -> str:
        return ContextSummarizer.extractive_fallback(groups)

    @staticmethod
    def _strip_think(text: str) -> str:
        return ContextSummarizer.strip_think(text)

    @staticmethod
    def _accept_summary(text: str) -> bool:
        return ContextSummarizer.accept_summary(text)

    def _summarize_groups(
        self,
        groups: list[list[HistoryMessage]],
        *,
        templates: CompressTemplates | None = None,
        policy: str = "",
        prior_compressed: str = "",
        on_failure_keep: str = "",
        summary_budget: int = 1200,
        prompt: str = "",
        session_id: str = "",
    ) -> tuple[str, bool]:
        """Delegate for tests; production path uses ``fold_middle``."""
        return self._summarizer.summarize(
            groups,
            templates=templates,
            policy=policy,
            prior_compressed=prior_compressed,
            on_failure_keep=on_failure_keep,
            summary_budget=summary_budget,
            prompt=prompt,
            session_id=session_id,
        )
