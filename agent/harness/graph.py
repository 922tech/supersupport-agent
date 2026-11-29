from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from harness.hitl import ConfirmationRequired, PendingConfirmation

from harness.config import get_settings
from harness.judge import AnswerJudge, JudgeVerdict
from harness.prompts import SYSTEM_PROMPT_NO_TOOLS
from harness.live_tts import LiveTtsBridge
from harness.usage import (
    estimate_message_tokens,
    parse_usage_from_message,
    record_and_emit_usage,
)
from harness.runtime import (
    tts_enabled,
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
from harness.enums import CheckpointStatus
from harness.mid_turn import checkpoint_after_successful_tool_round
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
        builder.add_node("tools", self._tools_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges(
            "agent", self._route, {"tools": "tools", "end": END}
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"agent": "agent", "end": END},
        )
        return builder.compile()

    def _route_after_tools(self, state: AgentState) -> str:
        if state.get("status") == CheckpointStatus.AWAITING_CONFIRMATION:
            return "end"
        return "agent"

    def _tools_node(
        self, state: AgentState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """Run tools; on ConfirmationRequired pause the turn (no MCP call yet)."""
        messages = list(state.get("messages") or [])
        if not messages:
            return {}
        last = messages[-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return {}

        tool_by_name = {t.name: t for t in self._tools_for_turn()}
        tool_messages: list[ToolMessage] = []
        for tc in last.tool_calls:
            name = str(tc.get("name") or "")
            args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            call_id = str(tc.get("id") or "")
            tool = tool_by_name.get(name)
            if tool is None:
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "ok": False,
                                "error": "TOOL_NOT_AVAILABLE_THIS_TURN",
                                "retry": False,
                                "tool": name,
                                "message": (
                                    "Tool not available in current turn; "
                                    "do not retry it."
                                ),
                            }
                        ),
                        tool_call_id=call_id or "unknown",
                        name=name or None,
                    )
                )
                continue
            try:
                result = tool.invoke(args)
            except ConfirmationRequired as exc:
                pending = exc.pending
                if not pending.tool_call_id:
                    pending.tool_call_id = call_id
                if not pending.call_id:
                    pending.call_id = call_id
                return {
                    "messages": tool_messages,
                    "status": CheckpointStatus.AWAITING_CONFIRMATION,
                    "confirmation_id": pending.confirmation_id,
                    "pending": pending.to_dict(),
                    "reply": "",
                }
            except Exception as exc:  # noqa: BLE001
                result = f'{{"ok": false, "error": {exc!r}}}'
            content = result if isinstance(result, str) else str(result)
            tool_messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call_id or "unknown",
                    name=name or None,
                )
            )
        checkpoint_after_successful_tool_round(dict(state), tool_messages)
        return {
            "messages": tool_messages,
            "status": CheckpointStatus.COMPLETE,
        }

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
        user_id = (state.get("user_id") or "").strip()

        # Build F0–F6 once per turn so the left prefix stays byte-stable across
        # ReAct tool rounds; mid-turn only appends working tool messages.
        if not state.get("messages"):
            ctx_update = self._context.build(
                session_id, user_text, user_id=user_id
            )
            record_turn_context(dict(ctx_update))
            merged: AgentState = {**state, **ctx_update}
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

        # Live context fill before this LLM round (tiktoken vs budget_total).
        from harness.config import get_settings

        record_and_emit_usage(
            context_used=estimate_message_tokens(lc_messages),
            context_budget=int(get_settings().budget_total),
        )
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

    def _tools_for_turn(self):
        """Core tools filtered by session memory flag (MCP still via meta-tools)."""
        from harness.turn_scope import get_turn_scope

        memory_on = True
        scope = get_turn_scope()
        if scope is not None:
            memory_on = bool(scope.memory_enabled)
        return get_agent_tools(memory_enabled=memory_on)

    def _llm_for_turn(self):
        tools = self._tools_for_turn()
        # Reuse the pre-bound LLM when the full core set is active.
        if len(tools) == len(self._tools):
            return self._llm, tools
        return self._llm_factory.create(tools=tools), tools

    def _stream_llm(
        self,
        lc_messages: list,
        config: RunnableConfig | None,
    ) -> tuple[AIMessage, bool, LiveTtsBridge]:
        """Stream tokens + sentence TTS; return AIMessage for graph routing."""
        accumulated: AIMessageChunk | None = None
        streamed = False
        tts = LiveTtsBridge(enabled=bool(tts_enabled.get()))
        llm, _tools = self._llm_for_turn()
        last_in = 0
        last_out = 0
        for chunk in llm.stream(lc_messages, config=config):
            if not isinstance(chunk, AIMessageChunk):
                # Fallback: treat as a full message (non-streaming providers).
                if isinstance(chunk, AIMessage):
                    text = self._message_text(chunk)
                    if text:
                        emit_token(text)
                        tts.feed(text)
                        streamed = True
                    inp, out = parse_usage_from_message(chunk)
                    if inp or out:
                        record_and_emit_usage(input_tokens=inp, output_tokens=out)
                    return chunk, streamed, tts
                continue
            delta = self._message_text(chunk)
            if delta:
                emit_token(delta)
                tts.feed(delta)
                streamed = True
            inp, out = parse_usage_from_message(chunk)
            if inp or out:
                # Stream chunk usually carries cumulative usage for this call;
                # record only the delta vs last seen on this stream.
                d_in = max(0, inp - last_in)
                d_out = max(0, out - last_out)
                last_in, last_out = inp, out
                if d_in or d_out:
                    record_and_emit_usage(input_tokens=d_in, output_tokens=d_out)
            if accumulated is None:
                accumulated = chunk
            else:
                accumulated = accumulated + chunk  # type: ignore[assignment]

        if accumulated is None:
            return AIMessage(content=""), False, tts
        # Final fallback if usage only landed on the accumulated message.
        if last_in == 0 and last_out == 0:
            inp, out = parse_usage_from_message(accumulated)
            if inp or out:
                record_and_emit_usage(input_tokens=inp, output_tokens=out)
        return (
            AIMessage(
                content=accumulated.content,
                additional_kwargs=dict(accumulated.additional_kwargs or {}),
                response_metadata=dict(accumulated.response_metadata or {}),
                tool_calls=list(accumulated.tool_calls or []),
                invalid_tool_calls=list(accumulated.invalid_tool_calls or []),
                id=accumulated.id,
                usage_metadata=getattr(accumulated, "usage_metadata", None),
            ),
            streamed,
            tts,
        )

    @staticmethod
    def _message_text(msg: AIMessage | AIMessageChunk) -> str:
        """Visible answer text only. Does not parse ``<think>`` tags (OpenRouter/OpenAI)."""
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



    def run(
        self,
        session_id: str,
        user_text: str,
        *,
        user_id: str = "",
        max_turns: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Single ReAct turn. Returns (reply, final state) for outbox persistence."""
        settings = get_settings()
        uid = (user_id or "").strip()
        with langfuse_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=uid,
        ) as lf_config:
            round_cfg = dict(lf_config or {})
            if round_cfg:
                round_cfg["run_name"] = "react-round-1"
            if max_turns is not None:
                round_cfg["recursion_limit"] = int(max_turns)
            out = self._app.invoke(
                {
                    "session_id": session_id,
                    "user_id": uid,
                    "user_text": user_text,
                    "reply": "",
                    "messages": [],
                    "judge_feedback": "",
                    "previous_draft": "",
                    "was_compressed": False,
                    "status": CheckpointStatus.COMPLETE,
                    "confirmation_id": "",
                    "pending": {},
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

    def continue_after_tool_result(
        self,
        *,
        session_id: str,
        user_text: str,
        user_id: str,
        turn_modules: dict[str, Any],
        messages: list[Any],
        tool_message: ToolMessage,
    ) -> tuple[str, dict[str, Any]]:
        """Resume ReAct after HITL approve/reject ToolMessage is appended."""
        settings = get_settings()
        uid = (user_id or "").strip()
        with langfuse_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=uid,
        ) as lf_config:
            round_cfg = dict(lf_config or {})
            if round_cfg:
                round_cfg["run_name"] = "react-resume"
            inv: dict[str, Any] = {
                "session_id": session_id,
                "user_id": uid,
                "user_text": user_text,
                "reply": "",
                "messages": list(messages or []) + [tool_message],
                "judge_feedback": "",
                "previous_draft": "",
                "was_compressed": bool(turn_modules.get("was_compressed")),
                "status": CheckpointStatus.COMPLETE,
                "confirmation_id": "",
                "pending": {},
            }
            for k in (
                "system",
                "user_md",
                "agent_md",
                "ltm",
                "start_turns",
                "compressed",
                "compressed_through",
                "middle_turns",
                "tail_turns",
                "datetime_line",
            ):
                if k in turn_modules:
                    inv[k] = turn_modules[k]
            out = self._app.invoke(inv, config=round_cfg or None)
            reply = (out.get("reply") or "").strip()
            if not reply:
                for m in reversed(out.get("messages") or []):
                    if isinstance(m, AIMessage) and not m.tool_calls:
                        c = m.content
                        reply = c.strip() if isinstance(c, str) else str(c)
                        break
            set_turn_output(lf_config, reply=reply)
            return reply, dict(out or {})

    def _fallback_no_tools(
        self,
        *,
        session_id: str,
        user_text: str,
        user_id: str = "",
        draft_reply: str,
        verdict: JudgeVerdict,
        config: RunnableConfig | None,
    ) -> str:
        """Same SuperSupport role, no tools: answer from current context after judge reject."""
        ctx = self._context.build(session_id, user_text, user_id=user_id)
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
