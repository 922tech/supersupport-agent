from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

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
from harness.prompts import SYSTEM_PROMPT_NO_TOOLS, turn_budget_parts
from harness.live_tts import LiveTtsBridge
from harness.usage import (
    estimate_message_tokens,
    parse_cost_from_message,
    parse_usage_from_message,
    record_and_emit_usage,
)
from harness.i18n import t_turn
from harness.runtime import (
    tts_enabled,
    emit_status,
    emit_token,
    emit_token_clear,
)
from harness.context import ContextManager
from harness.llm import OpenRouterChatFactory
from harness.observability import (
    observe_bridge,
    observe_turn,
    record_turn_context,
    set_turn_output,
)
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
from harness.turn_cancel import (
    TurnCancelled,
    is_turn_stop_requested,
    raise_if_turn_cancelled,
)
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
        self._app = self._compile(post_draft=False)
        self._app_bridge = self._compile(post_draft=True)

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
        self._app = self._compile(post_draft=False)
        self._app_bridge = self._compile(post_draft=True)


    def _compile(self, *, post_draft: bool = False):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_edge(START, "agent")
        if post_draft:
            builder.add_node("bridge", self._bridge_node)
            builder.add_conditional_edges(
                "agent",
                self._route_with_bridge,
                {"tools": "tools", "bridge": "bridge", "end": END},
            )
            builder.add_conditional_edges(
                "bridge",
                self._route_after_bridge,
                {"agent": "agent", "end": END},
            )
        else:
            builder.add_conditional_edges(
                "agent", self._route, {"tools": "tools", "end": END}
            )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"agent": "agent", "end": END},
        )
        return builder.compile()

    def _route_with_bridge(self, state: AgentState) -> str:
        msgs = state.get("messages") or []
        if not msgs:
            return "end"
        last = msgs[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "bridge"

    def _route_after_bridge(self, state: AgentState) -> str:
        if state.get("bridge_continue"):
            return "agent"
        return "end"

    def _bridge_node(
        self, state: AgentState, config: RunnableConfig | None = None
    ) -> dict[str, Any]:
        """Post-draft external reasoning gate (compile-time graph only)."""
        from harness.bridge import (
            BridgeInput,
            BridgeOutput,
            BridgeRunHandle,
            feedback_as_system_text,
            history_content_from_output,
            pack_bridge_context,
        )
        from harness.clients import get_agent_bridge
        from harness.turn_scope import (
            append_bridge_history,
            clear_bridge_handle,
            get_turn_scope,
            set_bridge_handle,
        )

        scope = get_turn_scope()
        binding = None if scope is None else scope.bridges.post_draft
        if binding is None or not binding.is_active():
            logger.info(
                "post_draft bridge skip active=%s canvas_id=%r",
                False if binding is None else binding.is_active(),
                "" if binding is None else binding.canvas_id,
            )
            return {"bridge_continue": False}
        logger.info(
            "post_draft bridge start canvas_id=%s round=%s",
            binding.canvas_id,
            int(state.get("bridge_round") or 1),
        )

        round_i = int(state.get("bridge_round") or 1)
        max_feedback_calls = max(1, int(binding.max_feedback_calls or 1))
        draft = (state.get("reply") or "").strip()
        if not draft:
            msgs = state.get("messages") or []
            for m in reversed(msgs):
                if isinstance(m, AIMessage) and not m.tool_calls:
                    c = m.content
                    draft = c.strip() if isinstance(c, str) else str(c or "")
                    break

        packed = pack_bridge_context(
            structured_turns=self._context.structured_turns(
                str(state.get("session_id") or "")
            ),
            n_last_turns=binding.context.n_last_turns,
            include=binding.context.include,
            in_turn_messages=state.get("messages") or [],
        )
        bridge_input = BridgeInput(
            round=round_i,
            max_feedback_calls=max_feedback_calls,
            phase="post_draft",
            session_id=str(state.get("session_id") or ""),
            user_text=str(state.get("user_text") or ""),
            draft=draft,
            context={
                "n_last_turns": binding.context.n_last_turns,
                "include": list(binding.context.include),
                "messages": packed,
            },
        )

        def _on_event(ev: dict[str, Any]) -> None:
            msg = ""
            if isinstance(ev, dict):
                msg = str(ev.get("content") or ev.get("message") or "").strip()
            if msg:
                emit_status(msg)

        handle = BridgeRunHandle(
            agent_id=binding.canvas_id,
            session_id=str(state.get("session_id") or ""),
            phase="post_draft",
            round=round_i,
            execution=binding.execution,
        )
        set_bridge_handle(handle)
        try:
            with observe_bridge(
                phase="post_draft",
                agent_id=binding.canvas_id,
                session_id=str(state.get("session_id") or ""),
                round=round_i,
                execution=str(binding.execution),
                inputs=bridge_input.to_inputs(),
            ) as bridge_obs:
                out: BridgeOutput = get_agent_bridge().run(
                    binding.canvas_id,
                    bridge_input,
                    stream=True,
                    on_event=_on_event,
                    execution=binding.execution,
                )
                try:
                    bridge_obs["set_output"](out.model_dump())
                except Exception:  # noqa: BLE001
                    logger.warning("post_draft bridge set_output failed", exc_info=True)
        except Exception:  # noqa: BLE001
            logger.exception("post_draft bridge failed; accepting draft")
            return {"bridge_continue": False, "bridge_round": round_i}
        finally:
            clear_bridge_handle()

        if out.workflow_run_id:
            handle.workflow_run_id = out.workflow_run_id

        if out.persist_history:
            append_bridge_history(
                history_content_from_output(out),
                phase="post_draft",
                round=round_i,
            )

        run_id = (out.workflow_run_id or "").strip()

        if out.approved:
            upd = {
                "bridge_continue": False,
                "bridge_round": round_i,
                "judge_feedback": "",
                "previous_draft": "",
            }
            if run_id:
                upd["bridge_workflow_run_id"] = run_id
            return upd

        if round_i >= max_feedback_calls:
            emit_status(t_turn("status_continuing_draft"))
            upd = {
                "bridge_continue": False,
                "bridge_round": round_i,
                "judge_feedback": "",
                "previous_draft": "",
            }
            if run_id:
                upd["bridge_workflow_run_id"] = run_id
            return upd

        feedback_s = feedback_as_system_text(out.feedback)
        upd = {
            "bridge_continue": True,
            "bridge_round": round_i + 1,
            "judge_feedback": feedback_s,
            "previous_draft": draft,
            "reply": "",
        }
        if run_id:
            upd["bridge_workflow_run_id"] = run_id
        return upd



    def _app_for_turn(self):
        from harness.turn_scope import get_turn_scope

        scope = get_turn_scope()
        if scope is not None and scope.bridges.post_draft.is_active():
            return self._app_bridge
        return self._app

    def _route_after_tools(self, state: AgentState) -> str:
        if state.get("status") == CheckpointStatus.AWAITING_CONFIRMATION:
            return "end"
        if is_turn_stop_requested(str(state.get("session_id") or "")):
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
            from harness.tool_call_ids import normalize_tool_call_id

            call_id = normalize_tool_call_id(str(tc.get("id") or ""))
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
        raise_if_turn_cancelled(str(state.get("session_id") or ""))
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
        raise_if_turn_cancelled(session_id)

        # Build F0–F6 once per turn so the left prefix stays byte-stable across
        # ReAct tool rounds; mid-turn only appends working tool messages.
        if not state.get("messages"):
            from harness.state import floors_of
            from harness.turn_scope import get_turn_bridge_runtime

            rt = get_turn_bridge_runtime()
            if (
                rt is not None
                and rt.context_prepared
                and rt.floors is not None
                and state.get("datetime_line") is not None
            ):
                ctx_update = dict(floors_of(state))
            else:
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
                    "Revision notes on your previous draft (retry with tools allowed):\n"
                    f"{feedback}\n"
                )
                if draft:
                    note += f"\nPrevious draft:\n{draft}\n"
                # Insert before the roof HumanMessage (F6 may trail after it).
                roof_i = next(
                    (
                        i
                        for i in range(len(lc_messages) - 1, -1, -1)
                        if lc_messages[i].__class__.__name__ == "HumanMessage"
                    ),
                    None,
                )
                if roof_i is not None:
                    lc_messages = [
                        *lc_messages[:roof_i],
                        SystemMessage(content=note),
                        *lc_messages[roof_i:],
                    ]
                else:
                    lc_messages = [*lc_messages, SystemMessage(content=note)]
                emit_status(t_turn("status_revising_draft"))
            else:
                emit_status(t_turn("status_thinking"))
        else:
            ctx_update = {}
            # Same F0–F6 + roof from modules already on state, then in-turn trail
            # (full tool outputs — stubs are only for later-turn history replay).
            lc_messages = [
                *self._context.to_llm_messages(state),
                *list(state["messages"]),
            ]
            feedback = (state.get("judge_feedback") or "").strip()
            draft = (state.get("previous_draft") or "").strip()
            if feedback:
                note = (
                    "Revision notes on your previous draft "
                    "(retry with tools allowed):\n"
                    f"{feedback}\n"
                )
                if draft:
                    note += f"\nPrevious draft:\n{draft}\n"
                lc_messages = [*lc_messages, SystemMessage(content=note)]
                emit_status(t_turn("status_revising_draft"))
                ctx_update = {
                    **ctx_update,
                    "judge_feedback": "",
                    "previous_draft": "",
                }


        # Call-local turn-budget note (not persisted into state messages).
        # Prefer scope.max_llm_calls; recursion_limit is 2× that (agent + tools).
        from harness.turn_scope import get_turn_scope

        llm_cap = None
        scope = get_turn_scope()
        if scope is not None and scope.max_llm_calls is not None:
            try:
                if int(scope.max_llm_calls) > 0:
                    llm_cap = int(scope.max_llm_calls)
            except (TypeError, ValueError):
                llm_cap = None
        if llm_cap is None and config is not None:
            try:
                rl = config.get("recursion_limit")
                if rl is not None and int(rl) > 0:
                    llm_cap = max(1, int(rl) // 2)
            except (TypeError, ValueError, AttributeError):
                llm_cap = None

        allow_tools = True
        if llm_cap is not None:
            prior_llm = sum(
                1
                for m in (state.get("messages") or [])
                if isinstance(m, AIMessage)
            )
            budget_note, allow_tools = turn_budget_parts(
                current=prior_llm + 1,
                max_llm_calls=int(llm_cap),
            )
            if budget_note:
                lc_messages = [*lc_messages, SystemMessage(content=budget_note)]

        # Live context fill before this LLM round (tiktoken vs budget_total).
        from harness.config import get_settings

        record_and_emit_usage(
            context_used=estimate_message_tokens(lc_messages),
            context_budget=int(get_settings().budget_total),
        )
        result, streamed, tts = self._stream_llm(
            lc_messages, config=config, allow_tools=allow_tools
        )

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
        """Core tools + optional bound MCP tools (native F2 / tools=)."""
        from harness.tools.bound_mcp import build_bound_mcp_tools
        from harness.turn_scope import get_turn_scope

        memory_on = True
        bound: dict = {}
        scope = get_turn_scope()
        if scope is not None:
            memory_on = bool(scope.memory_enabled)
            bound = dict(scope.bound_mcp_tools or {})
        tools = list(get_agent_tools(memory_enabled=memory_on))
        if bound:
            tools.extend(build_bound_mcp_tools(bound))
        return tools

    def _llm_for_turn(self, *, allow_tools: bool = True):
        from harness.turn_scope import get_turn_scope

        scope = get_turn_scope()
        turn_llm = None if scope is None else scope.llm
        if not allow_tools:
            # Final budget call: unbound model so tool_calls cannot be emitted.
            if turn_llm is not None:
                return self._llm_factory.create(tools=None, turn_llm=turn_llm), []
            return self._llm_factory.create(tools=None), []
        tools = self._tools_for_turn()
        if turn_llm is not None:
            return self._llm_factory.create(tools=tools, turn_llm=turn_llm), tools
        # Reuse the pre-bound LLM when the full core set is active.
        if len(tools) == len(self._tools):
            return self._llm, tools
        return self._llm_factory.create(tools=tools), tools

    def _stream_llm(
        self,
        lc_messages: list,
        config: RunnableConfig | None,
        *,
        allow_tools: bool = True,
    ) -> tuple[AIMessage, bool, LiveTtsBridge]:
        """Stream tokens + sentence TTS; return AIMessage for graph routing."""
        accumulated: AIMessageChunk | None = None
        streamed = False
        tts = LiveTtsBridge(enabled=bool(tts_enabled.get()))
        llm, _tools = self._llm_for_turn(allow_tools=allow_tools)
        last_in = 0
        last_out = 0
        last_cost = 0.0
        recorded_cost_entry = False

        def _safe_cost(message: Any) -> tuple[float, dict | None]:
            try:
                return parse_cost_from_message(message)
            except Exception:  # noqa: BLE001
                return 0.0, None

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
                    cost, cost_entry = _safe_cost(chunk)
                    if inp or out or cost or cost_entry:
                        record_and_emit_usage(
                            input_tokens=inp,
                            output_tokens=out,
                            cost=cost,
                            cost_entry=cost_entry,
                        )
                    return chunk, streamed, tts
                continue
            if is_turn_stop_requested():
                tts.cancel()
                if streamed:
                    emit_token_clear()
                raise TurnCancelled()
            delta = self._message_text(chunk)
            if delta:
                emit_token(delta)
                tts.feed(delta)
                streamed = True
            inp, out = parse_usage_from_message(chunk)
            cost, cost_entry = _safe_cost(chunk)
            if inp or out or cost or cost_entry:
                # Stream chunk usually carries cumulative usage for this call;
                # record only the delta vs last seen on this stream.
                d_in = max(0, inp - last_in)
                d_out = max(0, out - last_out)
                try:
                    d_cost = max(0.0, float(cost or 0.0) - last_cost)
                    last_cost = max(last_cost, float(cost or 0.0))
                except (TypeError, ValueError):
                    d_cost = 0.0
                last_in, last_out = inp, out
                entry = None
                if cost_entry and not recorded_cost_entry:
                    entry = cost_entry
                    recorded_cost_entry = True
                elif cost_entry and d_cost:
                    entry = cost_entry
                if d_in or d_out or d_cost or entry:
                    record_and_emit_usage(
                        input_tokens=d_in,
                        output_tokens=d_out,
                        cost=d_cost,
                        cost_entry=entry,
                    )
            if accumulated is None:
                accumulated = chunk
            else:
                accumulated = accumulated + chunk  # type: ignore[assignment]

        if accumulated is None:
            return AIMessage(content=""), False, tts
        # Final fallback if usage only landed on the accumulated message.
        if last_in == 0 and last_out == 0 and last_cost == 0.0:
            inp, out = parse_usage_from_message(accumulated)
            cost, cost_entry = _safe_cost(accumulated)
            if inp or out or cost or cost_entry:
                record_and_emit_usage(
                    input_tokens=inp,
                    output_tokens=out,
                    cost=cost,
                    cost_entry=cost_entry,
                )
        from harness.tool_call_ids import normalize_tool_calls

        return (
            AIMessage(
                content=accumulated.content,
                additional_kwargs=dict(accumulated.additional_kwargs or {}),
                response_metadata=dict(accumulated.response_metadata or {}),
                tool_calls=normalize_tool_calls(list(accumulated.tool_calls or [])),
                invalid_tool_calls=normalize_tool_calls(
                    list(accumulated.invalid_tool_calls or [])
                ),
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
            "retrieve_kb": "status_retrieve_kb",
            "list_pages": "status_list_pages",
            "search_session": "status_search_session",
            "list_mcp_tools": "status_list_mcp_tools",
            "call_mcp_tool": "status_call_mcp_tool",
            "memory_edit": "status_memory_edit",
            "memory_read": "status_memory_read",
        }
        for n in names:
            if n in hints:
                return t_turn(hints[n])
        if names:
            return t_turn("status_using_tool", name=names[0].replace("_", " "))
        return t_turn("status_working")



    def run(
        self,
        session_id: str,
        user_text: str,
        *,
        user_id: str = "",
        max_llm_calls: int | None = None,
        obs_config: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Single ReAct turn. Returns (reply, final state) for outbox persistence.

        When ``obs_config`` is provided (TurnService already opened ``observe_turn``
        so pre_turn can nest under the same root), reuse it — do not open a nested
        turn span.
        """
        settings = get_settings()
        uid = (user_id or "").strip()
        from harness.turn_scope import get_turn_scope

        def _run_with_obs(obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            round_cfg = dict(obs or {})
            if round_cfg:
                round_cfg["run_name"] = "react-round-1"
            if max_llm_calls is not None:
                # agent + tools nodes per LLM call
                round_cfg["recursion_limit"] = max(1, int(max_llm_calls)) * 2
            from harness.turn_scope import get_turn_bridge_runtime

            init_state: dict[str, Any] = {
                "session_id": session_id,
                "user_id": uid,
                "user_text": user_text,
                "reply": "",
                "messages": [],
                "judge_feedback": "",
                "previous_draft": "",
                "bridge_round": 1,
                "bridge_continue": False,
                "bridge_workflow_run_id": "",
                "was_compressed": False,
                "status": CheckpointStatus.COMPLETE,
                "confirmation_id": "",
                "pending": {},
            }
            rt = get_turn_bridge_runtime()
            if rt is not None and rt.context_prepared and rt.floors:
                init_state.update(rt.floors)
            out = self._app_for_turn().invoke(
                init_state,
                config=round_cfg or None,
            )
            reply = (out.get("reply") or "").strip()
            if not reply:
                for m in reversed(out.get("messages") or []):
                    if isinstance(m, AIMessage) and not m.tool_calls:
                        c = m.content
                        reply = c.strip() if isinstance(c, str) else str(c)
                        break
            set_turn_output(obs, reply=reply)
            return reply, dict(out or {})

        if obs_config is not None:
            return _run_with_obs(dict(obs_config))

        _scope = get_turn_scope()
        _turn_cfg = _scope.for_trace() if _scope is not None else {}
        with observe_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=uid,
            turn_config=_turn_cfg,
        ) as fresh_obs:
            return _run_with_obs(dict(fresh_obs or {}))

            # --- judge loop (disabled) ---
            # max_feedback_calls = max(1, int(settings.judge_max_rounds))
            # judge_feedback = ""
            # previous_draft = ""
            # last_reply = ""
            # last_verdict = None
            # for round_i in range(1, max_feedback_calls + 1):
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
        from harness.turn_scope import get_turn_scope

        _scope = get_turn_scope()
        _turn_cfg = _scope.for_trace() if _scope is not None else {}
        with observe_turn(
            session_id=session_id,
            user_text=user_text,
            user_id=uid,
            turn_config=_turn_cfg,
        ) as obs_config:
            round_cfg = dict(obs_config or {})
            if round_cfg:
                round_cfg["run_name"] = "react-resume"
            if _scope is not None and _scope.max_llm_calls is not None:
                try:
                    if int(_scope.max_llm_calls) > 0:
                        round_cfg["recursion_limit"] = max(
                            1, int(_scope.max_llm_calls)
                        ) * 2
                except (TypeError, ValueError):
                    pass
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
            out = self._app_for_turn().invoke(inv, config=round_cfg or None)
            reply = (out.get("reply") or "").strip()
            if not reply:
                for m in reversed(out.get("messages") or []):
                    if isinstance(m, AIMessage) and not m.tool_calls:
                        c = m.content
                        reply = c.strip() if isinstance(c, str) else str(c)
                        break
            set_turn_output(obs_config, reply=reply)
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
        # Keep caller persona; swap only the harness SystemMessage for no-tools.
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
        roof_i = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i].__class__.__name__ == "HumanMessage"
            ),
            None,
        )
        if roof_i is not None:
            messages = [*messages[:roof_i], judge_note, *messages[roof_i:]]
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
