from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from harness.config import get_settings
from harness.judge import AnswerJudge, JudgeVerdict
from harness.prompts import SYSTEM_PROMPT_NO_TOOLS
from harness.live_tts import LiveTtsBridge
from harness.runtime import (
    tts_enabled,
    current_user_id,
    emit_status,
    emit_token,
    emit_token_clear,
)
from harness.context import ContextManager
from harness.llm import OpenRouterChatFactory
from harness.observability import langfuse_turn, record_turn_context, set_turn_output
from harness.clients import (
    get_checkpoint_repo,
    get_history_repo,
    get_ltm_repo,
    get_memory_repo,
)
from harness.repos.checkpoint import CheckpointRepository
from harness.repos.history import HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository
from harness.state import AgentState
from harness.tools import CORE_TOOLS, get_agent_tools


class SupportAgentGraph:
    """LangGraph agent with tools; context via ContextManager → AgentState modules."""

    def __init__(
        self,
        history: HistoryRepository | None = None,
        memory: SessionMemoryRepository | None = None,
        ltm: LongTermMemoryRepository | None = None,
        checkpoint: CheckpointRepository | None = None,
        llm_factory: OpenRouterChatFactory | None = None,
    ) -> None:
        self._history = history or get_history_repo()
        self._memory = memory or get_memory_repo()
        self._ltm = ltm if ltm is not None else get_ltm_repo()
        self._checkpoint = checkpoint if checkpoint is not None else get_checkpoint_repo()
        self._context = ContextManager(
            self._history,
            self._memory,
            self._ltm,
            checkpoint_repo=self._checkpoint,
        )
        factory = llm_factory or OpenRouterChatFactory()
        self._llm_factory = factory
        self._tools = list(CORE_TOOLS)
        self._llm = factory.create(tools=self._tools)
        # self._judge = AnswerJudge(factory)  # judge disabled
        self._tool_node = ToolNode(self._tools)
        self._app = self._compile()

    def ensure_ready(self) -> None:
        self._history.ensure_ready()
        self._checkpoint.ensure_ready()
        self._ltm.ensure_ready()
        self._reload_tools()

    def _reload_tools(self) -> None:
        """Rebind the stable core tool list (MCP via list/call meta-tools)."""
        tools = get_agent_tools()
        self._tools = tools
        self._llm = self._llm_factory.create(tools=tools)
        self._tool_node = ToolNode(tools)
        self._app = self._compile()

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

        # Build F0–F6 once per turn so the left prefix stays byte-stable across
        # ReAct tool rounds; mid-turn only appends working tool messages.
        if not state.get("messages"):
            ctx_update = self._context.build(session_id, user_text)
            record_turn_context(ctx_update)
            merged: AgentState = {**state, **ctx_update}  # type: ignore[misc]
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
            ctx_update = {}
            # Same F0–F6 + roof from modules already on state, then in-turn trail
            # (full tool outputs — stubs are only for later-turn history replay).
            lc_messages = [
                *self._context.to_llm_messages(state),
                *list(state["messages"]),
            ]

        result, streamed, tts = self._stream_llm(lc_messages, config=config)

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
                tts.cancel()
                if streamed:
                    emit_token_clear()
                # Prefer model-written status line; fall back to tool-name hints.
                status = reply or self._status_for_tools(result.tool_calls)
                emit_status(status)
                # Don't treat the wait-line as the final user-facing reply.
                reply = ""
            else:
                tts.flush()

        return {
            **ctx_update,
            "messages": [result],
            "reply": reply or state.get("reply", ""),
        }

    def _stream_llm(
        self,
        lc_messages: list,
        config: RunnableConfig | None,
    ) -> tuple[AIMessage, bool, LiveTtsBridge]:
        """Stream tokens + sentence TTS; return AIMessage for graph routing."""
        accumulated: AIMessageChunk | None = None
        streamed = False
        tts = LiveTtsBridge(enabled=bool(tts_enabled.get()))
        for chunk in self._llm.stream(lc_messages, config=config):
            if not isinstance(chunk, AIMessageChunk):
                # Fallback: treat as a full message (non-streaming providers).
                if isinstance(chunk, AIMessage):
                    text = self._message_text(chunk)
                    if text:
                        emit_token(text)
                        tts.feed(text)
                        streamed = True
                    return chunk, streamed, tts
                continue
            delta = self._message_text(chunk)
            if delta:
                emit_token(delta)
                tts.feed(delta)
                streamed = True
            accumulated = chunk if accumulated is None else accumulated + chunk

        if accumulated is None:
            return AIMessage(content=""), False, tts
        return (
            AIMessage(
                content=accumulated.content,
                additional_kwargs=dict(accumulated.additional_kwargs or {}),
                response_metadata=dict(accumulated.response_metadata or {}),
                tool_calls=list(accumulated.tool_calls or []),
                invalid_tool_calls=list(accumulated.invalid_tool_calls or []),
                id=accumulated.id,
            ),
            streamed,
            tts,
        )

    @staticmethod
    def _message_text(msg: AIMessage | AIMessageChunk) -> str:
        content = getattr(msg, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for p in content:
                if isinstance(p, dict):
                    if p.get("type") == "text" or "text" in p:
                        parts.append(str(p.get("text") or ""))
                    elif isinstance(p.get("content"), str):
                        parts.append(p["content"])
                elif isinstance(p, str):
                    parts.append(p)
            return "".join(parts)
        return ""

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
            "list_mcp_tools": "Checking available MCP tools…",
            "call_mcp_tool": "Calling an MCP tool…",
                                                                        "memory_edit": "Saving that to memory…",
            "memory_read": "Reading session memory…",
        }
        for n in names:
            if n in hints:
                return hints[n]
        if names:
            return f"Using {names[0].replace('_', ' ')}…"
        return "Working on it…"



    def run(self, session_id: str, user_text: str) -> tuple[str, dict[str, Any]]:
        """Single ReAct turn. Returns (reply, final state) for outbox persistence."""
        settings = get_settings()
        with langfuse_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=(current_user_id.get() or settings.ltm_user_id),
        ) as lf_config:
            round_cfg = dict(lf_config or {})
            if round_cfg:
                round_cfg["run_name"] = "react-round-1"
            out = self._app.invoke(
                {
                    "session_id": session_id,
                    "user_text": user_text,
                    "reply": "",
                    "messages": [],
                    "judge_feedback": "",
                    "previous_draft": "",
                    "was_compressed": False,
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
            set_turn_output(lf_config, reply=reply)
            return reply, dict(out or {})

            # --- judge loop (disabled) ---
            # max_rounds = max(1, int(settings.judge_max_rounds))
            # judge_feedback = ""
            # previous_draft = ""
            # last_reply = ""
            # last_verdict = None
            # for round_i in range(1, max_rounds + 1):
            #     ... invoke react ...
            #     verdict = self._judge.evaluate(...)
            #     if verdict.approved: return reply
            #     ... retry / fallback_no_tools ...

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
