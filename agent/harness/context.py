from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from harness.config import Settings, get_settings
from harness.prompts import SYSTEM_PROMPT
from harness.repos.history import HistoryMessage, HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository
from harness.state import AgentState
from harness.token_budget import TokenBudget


class ContextManager:
    """Owns session context: load modules into AgentState, budget, build LLM messages."""

    def __init__(
        self,
        history: HistoryRepository,
        memory: SessionMemoryRepository,
        ltm: LongTermMemoryRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._history = history
        self._memory = memory
        self._ltm = ltm
        self._settings = settings or get_settings()

    def build(self, session_id: str, user_text: str) -> dict:
        """Assemble modular context fields for AgentState (partial update)."""
        s = self._settings
        tb = TokenBudget
        msgs = self._history.list_session(session_id)

        system = tb.truncate_to(SYSTEM_PROMPT, s.budget_system)
        user_md = tb.truncate_to(
            self._memory.read(session_id, "user"), s.budget_user_md
        )
        agent_md = tb.truncate_to(
            self._memory.read(session_id, "agent"), s.budget_agent_md
        )

        ltm_raw = ""
        if self._ltm is not None:
            ltm_raw = self._ltm.fetch(session_id, user_text)
        ltm = tb.truncate_to(ltm_raw, s.budget_ltm)

        pairs = self._as_pairs(msgs)
        start = pairs[: s.start_n]
        rest = pairs[s.start_n :]
        tail = rest[-s.tail_n :] if rest else []
        middle = rest[: -s.tail_n] if len(rest) > s.tail_n else []
        if len(middle) > s.middle_n:
            dropped = middle[: -s.middle_n]
            middle = middle[-s.middle_n :]
            compressed = tb.truncate_to(
                self._compress_stub(dropped), s.budget_compressed
            )
        else:
            compressed = ""

        start_turns = tb.truncate_to(self._fmt_pairs(start), s.budget_start_turns)
        middle_turns = tb.truncate_to(self._fmt_pairs(middle), s.budget_middle_turns)
        tail_turns = tb.truncate_to(self._fmt_pairs(tail), s.budget_tail_turns)
        datetime_line = datetime.now(timezone.utc).strftime(
            "Current datetime (UTC): %Y-%m-%d %H:%M:%S %Z"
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
        if used() > s.budget_total:
            compressed = ""
        if used() > s.budget_total:
            start_turns = ""

        return {
            "system": system,
            "user_md": user_md,
            "agent_md": agent_md,
            "ltm": ltm,
            "start_turns": start_turns,
            "compressed": compressed,
            "middle_turns": middle_turns,
            "tail_turns": tail_turns,
            "datetime_line": datetime_line,
            "session_id": session_id,
            "user_text": user_text,
        }

    def to_llm_messages(self, state: AgentState) -> list[BaseMessage]:
        """Build LangChain messages from modular AgentState context + user_text."""
        modules: list[str] = []
        # Always surface memory slots so the model knows they exist (even if empty).
        user_md = (state.get("user_md") or "").strip()
        agent_md = (state.get("agent_md") or "").strip()
        modules.append(
            "[USER.md]\n"
            + (user_md if user_md else "(empty — save durable user facts with memory_edit)")
        )
        modules.append(
            "[AGENT.md]\n"
            + (
                agent_md
                if agent_md
                else "(empty — save durable agent notes with memory_edit)"
            )
        )
        if state.get("ltm"):
            modules.append("[Long-term memory]\n" + state["ltm"])
        if state.get("start_turns"):
            modules.append("[Starting turns]\n" + state["start_turns"])
        if state.get("compressed"):
            modules.append("[Compressed middle]\n" + state["compressed"])
        if state.get("middle_turns"):
            modules.append("[Middle turns]\n" + state["middle_turns"])
        if state.get("datetime_line"):
            modules.append(state["datetime_line"])

        out: list[BaseMessage] = [
            SystemMessage(content=state.get("system") or SYSTEM_PROMPT)
        ]
        if modules:
            out.append(SystemMessage(content="\n\n".join(modules)))

        for role, content in self._parse_role_lines(state.get("tail_turns") or ""):
            if role == "assistant":
                out.append(AIMessage(content=content))
            else:
                out.append(HumanMessage(content=content))

        out.append(HumanMessage(content=state.get("user_text") or ""))
        return out

    @staticmethod
    def _parse_role_lines(block: str) -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        for line in (block or "").splitlines():
            if line.startswith("USER: "):
                rows.append(("user", line[6:]))
            elif line.startswith("ASSISTANT: "):
                rows.append(("assistant", line[11:]))
        return rows

    @staticmethod
    def _as_pairs(msgs: list[HistoryMessage]) -> list[list[HistoryMessage]]:
        pairs: list[list[HistoryMessage]] = []
        i = 0
        while i < len(msgs):
            if (
                msgs[i].role == "user"
                and i + 1 < len(msgs)
                and msgs[i + 1].role == "assistant"
            ):
                pairs.append([msgs[i], msgs[i + 1]])
                i += 2
            else:
                pairs.append([msgs[i]])
                i += 1
        return pairs

    @staticmethod
    def _fmt_pairs(pairs: list[list[HistoryMessage]]) -> str:
        lines: list[str] = []
        for pair in pairs:
            for m in pair:
                lines.append(f"{m.role.upper()}: {m.content}")
        return "\n".join(lines)

    @staticmethod
    def _compress_stub(pairs: list[list[HistoryMessage]]) -> str:
        return ContextManager._fmt_pairs(pairs)[:2000]
