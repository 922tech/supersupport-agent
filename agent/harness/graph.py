from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from harness.config import get_settings
from harness.judge import AnswerJudge, JudgeVerdict
from harness.prompts import SYSTEM_PROMPT_NO_TOOLS
from harness.runtime import emit_status
from harness.context import ContextManager
from harness.llm import OpenRouterChatFactory
from harness.observability import langfuse_turn, set_turn_output
from harness.repos.history import HistoryRepository, OpenSearchHistoryRepository
from harness.repos.ltm import LongTermMemoryRepository, Mem0LongTermMemoryRepository
from harness.repos.memory import FileSessionMemoryRepository, SessionMemoryRepository
from harness.state import AgentState
from harness.tools import ALL_TOOLS


class SupportAgentGraph:
    """LangGraph agent with tools; context via ContextManager → AgentState modules."""

    def __init__(
        self,
        history: HistoryRepository | None = None,
        memory: SessionMemoryRepository | None = None,
        ltm: LongTermMemoryRepository | None = None,
        llm_factory: OpenRouterChatFactory | None = None,
    ) -> None:
        self._history = history or OpenSearchHistoryRepository()
        self._memory = memory or FileSessionMemoryRepository()
        self._ltm = ltm if ltm is not None else Mem0LongTermMemoryRepository()
        self._context = ContextManager(self._history, self._memory, self._ltm)
        factory = llm_factory or OpenRouterChatFactory()
        self._llm_factory = factory
        self._llm = factory.create(tools=ALL_TOOLS)
        self._judge = AnswerJudge(factory)
        self._tool_node = ToolNode(ALL_TOOLS)
        self._app = self._compile()

    def ensure_ready(self) -> None:
        self._history.ensure_ready()
        self._ltm.ensure_ready()

    def _compile(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tool_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent", self._route, {"tools": "tools", "end": END}
        )
        builder.add_edge("tools", "agent")
        return builder.compile()

    def _route(self, state: AgentState) -> str:
        msgs = state.get("messages") or []
        if not msgs:
            return "end"
        last = msgs[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "end"

    def _agent_node(
        self, state: AgentState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        session_id = state["session_id"]
        user_text = state["user_text"]

        # Refresh modular context onto state each outer turn (first agent entry)
        ctx_update = self._context.build(session_id, user_text)
        merged: AgentState = {**state, **ctx_update}  # type: ignore[misc]

        if not state.get("messages"):
            lc_messages = self._context.to_llm_messages(merged)
            feedback = (state.get("judge_feedback") or "").strip()
            draft = (state.get("previous_draft") or "").strip()
            if feedback:
                note = (
                    "Judge feedback on your previous draft (retry with tools allowed):\n"
                    f"{feedback}\n"
                )
                if draft:
                    note += f"\nPrevious draft:\n{draft}\n"
                # Insert before the final user HumanMessage.
                if lc_messages and lc_messages[-1].__class__.__name__ == "HumanMessage":
                    lc_messages = [
                        *lc_messages[:-1],
                        SystemMessage(content=note),
                        lc_messages[-1],
                    ]
                else:
                    lc_messages = [*lc_messages, SystemMessage(content=note)]
                emit_status("Trying again with judge feedback…")
            else:
                emit_status("Thinking about your question…")
        else:
            lc_messages = list(state["messages"])

        result = self._llm.invoke(lc_messages, config=config)

        reply = ""
        if isinstance(result, AIMessage):
            content = result.content
            if isinstance(content, str):
                reply = content.strip()
            elif isinstance(content, list):
                reply = "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                ).strip()

            if result.tool_calls:
                # Prefer model-written status line; fall back to tool-name hints.
                status = reply or self._status_for_tools(result.tool_calls)
                emit_status(status)
                # Don't treat the wait-line as the final user-facing reply.
                reply = ""

        return {
            **ctx_update,
            "messages": [result],
            "reply": reply or state.get("reply", ""),
        }

    @staticmethod
    def _status_for_tools(tool_calls: list) -> str:
        names: list[str] = []
        for tc in tool_calls or []:
            if isinstance(tc, dict):
                n = tc.get("name") or ""
            else:
                n = getattr(tc, "name", "") or ""
            if n:
                names.append(str(n))
        hints = {
            "retrieve_kb": "Checking the product knowledge base…",
            "list_pages": "Looking up available help pages…",
            "search_session": "Searching earlier turns in this chat…",
            "memory_edit": "Saving something to session memory…",
            "memory_read": "Reading session memory…",
        }
        for n in names:
            if n in hints:
                return hints[n]
        if names:
            return f"Using {names[0].replace('_', ' ')}…"
        return "Working on it…"



    def run(self, session_id: str, user_text: str) -> str:
        """Tool agent ↔ judge for up to N rounds; no-tools fallback only on final failure."""
        settings = get_settings()
        max_rounds = max(1, int(settings.judge_max_rounds))
        with langfuse_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=settings.ltm_user_id,
        ) as lf_config:
            judge_feedback = ""
            previous_draft = ""
            last_reply = ""
            last_verdict = None

            for round_i in range(1, max_rounds + 1):
                round_cfg = dict(lf_config or {})
                if round_cfg:
                    round_cfg["run_name"] = f"react-round-{round_i}"
                out = self._app.invoke(
                    {
                        "session_id": session_id,
                        "user_text": user_text,
                        "reply": "",
                        "messages": [],
                        "judge_feedback": judge_feedback,
                        "previous_draft": previous_draft,
                    },
                    config=round_cfg or None,
                )
                reply = (out.get("reply") or "").strip()
                if not reply:
                    for m in reversed(out.get("messages") or []):
                        if isinstance(m, AIMessage) and not m.tool_calls:
                            c = m.content
                            reply = c.strip() if isinstance(c, str) else str(c)
                            break
                last_reply = reply or last_reply
                if not reply:
                    # Nothing to judge; break into fallback if we have a draft, else empty.
                    break

                emit_status(
                    "Reviewing the answer…"
                    if round_i == 1
                    else f"Reviewing retry {round_i}/{max_rounds}…"
                )
                judge_cfg = dict(lf_config or {})
                if judge_cfg:
                    judge_cfg["run_name"] = f"judge-round-{round_i}"
                verdict = self._judge.evaluate(
                    user_text=user_text,
                    draft_reply=reply,
                    config=judge_cfg or None,
                )
                last_verdict = verdict
                if verdict.approved:
                    set_turn_output(lf_config, reply=reply)
                    return reply

                tip_lines = [f"- {x}" for x in (verdict.improvements or []) if x]
                tips = "\n".join(tip_lines) if tip_lines else f"- {verdict.reason}"
                judge_feedback = (
                    f"Reason: {verdict.reason}\nSuggested improvements:\n{tips}"
                )
                previous_draft = reply

                if round_i < max_rounds:
                    emit_status("Updating the answer with tools…")
                    continue

                # Last round still rejected → no-tools SuperSupport, no further judge.
                emit_status("Final answer without tools…")
                fb_cfg = dict(lf_config or {})
                if fb_cfg:
                    fb_cfg["run_name"] = "fallback-no-tools"
                final = self._fallback_no_tools(
                    session_id=session_id,
                    user_text=user_text,
                    draft_reply=reply,
                    verdict=verdict,
                    config=fb_cfg or None,
                )
                set_turn_output(lf_config, reply=final)
                return final

            # No usable reply across rounds — last-resort no-tools if we have a verdict/draft.
            if last_reply and last_verdict is not None:
                emit_status("Final answer without tools…")
                fb_cfg = dict(lf_config or {})
                if fb_cfg:
                    fb_cfg["run_name"] = "fallback-no-tools"
                final = self._fallback_no_tools(
                    session_id=session_id,
                    user_text=user_text,
                    draft_reply=last_reply,
                    verdict=last_verdict,
                    config=fb_cfg or None,
                )
                set_turn_output(lf_config, reply=final)
                return final

            set_turn_output(lf_config, reply=last_reply)
            return last_reply


    def _fallback_no_tools(
        self,
        *,
        session_id: str,
        user_text: str,
        draft_reply: str,
        verdict: JudgeVerdict,
        config: RunnableConfig | None,
    ) -> str:
        """Same SuperSupport role, no tools: answer from current context after judge reject."""
        ctx = self._context.build(session_id, user_text)
        ctx["system"] = SYSTEM_PROMPT_NO_TOOLS
        merged = {
            **ctx,
            "session_id": session_id,
            "user_text": user_text,
        }
        messages = self._context.to_llm_messages(merged)  # type: ignore[arg-type]

        tip_lines = [f"- {x}" for x in (verdict.improvements or []) if x]
        tips = "\n".join(tip_lines) if tip_lines else f"- {verdict.reason}"
        judge_note = SystemMessage(
            content=(
                "A quality judge rejected the previous draft answer. "
                "You must produce a new spoken answer now.\n"
                f"Judge reason: {verdict.reason}\n"
                f"Suggested improvements:\n{tips}\n\n"
                f"Rejected draft:\n{draft_reply}\n"
            )
        )
        if messages and messages[-1].__class__.__name__ == "HumanMessage":
            messages = [*messages[:-1], judge_note, messages[-1]]
        else:
            messages = [*messages, judge_note]

        llm = self._llm_factory.create(temperature=0.3)  # no tools bound
        result = llm.invoke(messages, config=config)
        content = getattr(result, "content", "") or ""
        if isinstance(content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )
        revised = str(content).strip()
        return revised or draft_reply
