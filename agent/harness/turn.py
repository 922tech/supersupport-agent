from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import ToolMessage, messages_from_dict

from harness.bridge import (
    BridgeInput,
    BridgeOutput,
    BridgeRunHandle,
    feedback_as_system_text,
    history_content_from_output,
    pack_bridge_context,
    resolve_bridges,
)
from harness.clients import get_agent_bridge
from harness.observability import observe_bridge, observe_turn
from harness.config import DEFAULT_MAX_LLM_CALLS, MAX_VISIBLE_MESSAGES, get_settings
from harness.enums import ApprovalMode, CheckpointStatus
from harness.turn_cancel import TurnCancelled, bind_turn_cancel
from harness.graph import SupportAgentGraph
from harness.hitl import PendingConfirmation, ResumeClaim
from harness.i18n import t
from harness.usage import (
    TurnUsageMeter,
    bind_turn_usage,
    get_turn_usage,
    reset_turn_usage,
)
from harness.mid_turn import (
    MidTurnCheckpointGate,
    bind_mid_turn_gate,
    reset_mid_turn_gate,
)
from harness.runtime import (
    AudioAbortEmitter,
    AudioChunkEmitter,
    AudioEndEmitter,
    AudioStartEmitter,
    ClearEmitter,
    StatusEmitter,
    TokenEmitter,
    CheckpointEmitter,
    UsageEmitter,
    audio_abort_emitter,
    audio_chunk_emitter,
    audio_end_emitter,
    audio_start_emitter,
    status_emitter,
    token_clear_emitter,
    token_emitter,
    checkpoint_emitter,
    usage_emitter,
    tts_enabled,
)
from harness.idempotency import (
    IdempotencyConflictError,
    TurnIdempotencyClaim,
    TurnInProgressError,
    normalize_idempotency_key,
    request_hash as idem_request_hash,
)
from harness.attachments import (
    TurnAttachment,
    merge_user_text_with_attachments,
    normalize_attachments,
)
from harness.history_worker import HistoryRow
from harness.session import HarnessSession, get_harness_session
from harness.turn_scope import (
    bind_turn_scope,
    clear_bridge_handle,
    get_turn_bridge_runtime,
    make_turn_scope,
    set_bridge_handle,
    stop_active_bridge,
    append_bridge_history,
)
from harness.hooks import (
    BeforeTurnPatch,
    HookMessage,
    NoopTurnHooks,
    TurnHookArgs,
    TurnHooks,
    bind_active_patch,
    reset_active_patch,
    run_after_turn,
    run_before_turn,
)

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    reply: str
    session_id: str
    status: CheckpointStatus = CheckpointStatus.COMPLETE
    confirmation_id: str = ""
    pending: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False
    timeout_message: str = ""
    turn_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0
    fill: float = 0.0
    cost: float = 0.0
    cost_breakdown: list[dict[str, Any]] = field(default_factory=list)



def _apply_usage(result: TurnResult) -> TurnResult:
    meter = get_turn_usage()
    if meter is None:
        return result
    snap = meter.snapshot()
    result.input_tokens = snap.input_tokens
    result.output_tokens = snap.output_tokens
    result.total_tokens = snap.total_tokens
    result.context_used = snap.context_used
    result.context_budget = snap.context_budget
    result.fill = snap.fill
    result.cost = float(snap.cost or 0.0)
    result.cost_breakdown = list(snap.cost_breakdown or [])
    return result


class TurnService:
    """API-facing entry for a LangGraph user turn (persist via HarnessSession)."""

    def __init__(
        self,
        session: HarnessSession | None = None,
        graph: SupportAgentGraph | None = None,
        hooks: TurnHooks | None = None,
    ) -> None:
        self._session = session or get_harness_session()
        self._graph = graph or SupportAgentGraph(
            history=self._session.history,
            memory=self._session.memory,
            ltm=self._session.ltm,
            checkpoint=self._session.checkpoint,
        )
        # Share session config loader so F0 MCP block + memory flags resolve.
        ctx = getattr(self._graph, "_context", None)
        if ctx is not None:
            ctx._session_loader = self._session.get_session_config
        self._settings = get_settings()
        self._hooks: TurnHooks = hooks or NoopTurnHooks()

    @property
    def session(self) -> HarnessSession:
        return self._session

    def ensure_ready(self) -> None:
        self._session.ensure_ready()

        def _warmup() -> None:
            try:
                logger.info("background warmup: mem0 + graph starting")
                self._session.ltm.ensure_ready()
                self._graph.ensure_ready()
                logger.info("background warmup: ready")
            except Exception:
                logger.exception("background warmup failed")

        threading.Thread(target=_warmup, name="harness-warmup", daemon=True).start()


    def _bind_mid_turn_gate(self, session_id: str = "") -> MidTurnCheckpointGate:
        from harness.turn_scope import active_approval_mode

        cfg = self._session.get_session_config(session_id) if session_id else None
        every_n = 3 if cfg is None else int(cfg.mid_turn_checkpoint_every_n)
        min_interval = (
            60.0 if cfg is None else float(cfg.mid_turn_checkpoint_min_interval_s)
        )

        def persist(state, tool_messages, *, tool_rounds: int = 0):
            msgs = list(state.get("messages") or []) + list(tool_messages or [])
            return self._session.append_running_checkpoint(
                str(state.get("session_id") or ""),
                user_id=str(state.get("user_id") or ""),
                user_text=str(state.get("user_text") or ""),
                turn_out=dict(state),
                messages=msgs,
                approval_mode=active_approval_mode(),
                tool_rounds=int(tool_rounds or 0),
            )

        return MidTurnCheckpointGate(
            every_n=every_n,
            min_interval_s=min_interval,
            persist=persist,
        )


    def _prepare_bridge_context(
        self, session_id: str, user_text: str, *, user_id: str = ""
    ) -> None:
        """Build floors once so packer + agent share the same history load."""
        rt = get_turn_bridge_runtime()
        if rt is None or rt.context_prepared:
            return
        ctx = getattr(self._graph, "_context", None)
        if ctx is None or not hasattr(ctx, "build"):
            return
        floors = ctx.build(session_id, user_text, user_id=user_id)
        rt.floors = dict(floors)
        rt.context_prepared = True

    @staticmethod
    def _bridge_extra_history_rows() -> list[HistoryRow]:
        rt = get_turn_bridge_runtime()
        if rt is None or not rt.history_rows:
            return []
        return [
            HistoryRow(role="system", content=entry.content, tool_name="bridge")
            for entry in rt.history_rows
            if (entry.content or "").strip()
        ]

    def _run_pre_turn_bridge(
        self,
        *,
        scope,
        user_text: str,
        patch: BeforeTurnPatch,
    ) -> tuple[BeforeTurnPatch, str | None]:
        """Run pre_turn canvas once. Returns (patch, abort_reply_or_None)."""
        binding = scope.bridges.pre_turn
        if not (scope.hooks_enabled and binding.is_active()):
            msg = (
                "pre_turn bridge skip hooks_enabled=%s active=%s canvas_id=%r"
                % (
                    scope.hooks_enabled,
                    binding.is_active(),
                    getattr(binding, "canvas_id", ""),
                )
            )
            logger.info(msg)
            try:
                with open("/tmp/bridge_observe_spans.log", "a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
            except Exception:
                pass
            return patch, None
        logger.info(
            "pre_turn bridge start canvas_id=%s execution=%s",
            binding.canvas_id,
            binding.execution,
        )
        try:
            with open("/tmp/bridge_observe_spans.log", "a", encoding="utf-8") as fh:
                fh.write(
                    "pre_turn bridge start canvas_id=%s execution=%s\n"
                    % (binding.canvas_id, binding.execution)
                )
        except Exception:
            pass

        self._prepare_bridge_context(
            scope.session_id, user_text, user_id=scope.user_id
        )
        ctx = getattr(self._graph, "_context", None)
        structured = (
            ctx.structured_turns(scope.session_id)
            if ctx is not None and hasattr(ctx, "structured_turns")
            else []
        )
        packed = pack_bridge_context(
            structured_turns=structured,
            n_last_turns=binding.context.n_last_turns,
            include=binding.context.include,
            in_turn_messages=None,
        )
        bridge_input = BridgeInput(
            round=1,
            max_feedback_calls=1,
            phase="pre_turn",
            session_id=scope.session_id,
            user_text=user_text,
            draft="",
            context={
                "n_last_turns": binding.context.n_last_turns,
                "include": list(binding.context.include),
                "messages": packed,
            },
        )

        def _on_event(ev: dict[str, Any]) -> None:
            from harness.runtime import emit_status

            msg = ""
            if isinstance(ev, dict):
                msg = str(ev.get("content") or ev.get("message") or "").strip()
            if msg:
                emit_status(msg)

        handle = BridgeRunHandle(
            agent_id=binding.canvas_id,
            session_id=scope.session_id,
            phase="pre_turn",
            round=1,
            execution=binding.execution,
        )
        set_bridge_handle(handle)
        try:
            with observe_bridge(
                phase="pre_turn",
                agent_id=binding.canvas_id,
                session_id=scope.session_id,
                round=1,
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
                    logger.warning("pre_turn bridge set_output failed", exc_info=True)
        except Exception:  # noqa: BLE001
            logger.exception("pre_turn bridge failed; continuing")
            return patch, None
        finally:
            clear_bridge_handle()

        rt = get_turn_bridge_runtime()
        if rt is not None:
            rt.pre_turn_ran = True
            if out.workflow_run_id:
                # keep id visible for callers inspecting runtime; graph state later
                pass

        if out.persist_history:
            append_bridge_history(
                history_content_from_output(out),
                phase="pre_turn",
                round=1,
            )

        # Errors / invalid already mapped to approved=True by client/parser.
        if out.approved:
            note = feedback_as_system_text(out.feedback)
            if note:
                patch.messages = list(patch.messages or []) + [
                    HookMessage(role="system", content=note)
                ]
            return patch, None

        note = feedback_as_system_text(out.feedback)
        if note:
            patch.messages = list(patch.messages or []) + [
                HookMessage(role="system", content=note)
            ]
            if not (patch.system_append or "").strip():
                patch.system_append = note

        if binding.on_reject == "abort_turn":
            stop_active_bridge()
            if rt is not None:
                rt.aborted = True
            return patch, t("bridge_abort_turn", scope.locale)
        return patch, None



    @staticmethod
    def _safe_claim_float(raw: Any) -> float:
        try:
            val = float(raw or 0.0)
            if val != val:
                return 0.0
            return val
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _turn_result_from_claim_response(

        payload: dict[str, Any], *, session_id: str
    ) -> TurnResult:
        status_raw = str(payload.get("status") or CheckpointStatus.COMPLETE)
        try:
            status = CheckpointStatus(status_raw)
        except Exception:  # noqa: BLE001
            status = CheckpointStatus.COMPLETE
        breakdown = payload.get("cost_breakdown") or []
        if not isinstance(breakdown, list):
            breakdown = []
        return TurnResult(
            reply=str(payload.get("reply") or ""),
            session_id=str(payload.get("session_id") or session_id),
            status=status,
            confirmation_id=str(payload.get("confirmation_id") or ""),
            pending=dict(payload.get("pending") or {}),
            turn_id=str(payload.get("turn_id") or ""),
            input_tokens=int(payload.get("input_tokens") or 0),
            output_tokens=int(payload.get("output_tokens") or 0),
            total_tokens=int(payload.get("total_tokens") or 0),
            context_used=int(payload.get("context_used") or 0),
            context_budget=int(payload.get("context_budget") or 0),
            fill=float(payload.get("fill") or 0.0),
            cost=TurnService._safe_claim_float(payload.get("cost")),
            cost_breakdown=[dict(x) for x in breakdown if isinstance(x, dict)],
        )

    @staticmethod
    def _turn_result_to_claim_response(result: TurnResult) -> dict[str, Any]:
        return {
            "reply": result.reply,
            "session_id": result.session_id,
            "status": str(result.status),
            "confirmation_id": result.confirmation_id or "",
            "pending": dict(result.pending or {}),
            "turn_id": result.turn_id or "",
            "input_tokens": int(result.input_tokens or 0),
            "output_tokens": int(result.output_tokens or 0),
            "total_tokens": int(result.total_tokens or 0),
            "context_used": int(result.context_used or 0),
            "context_budget": int(result.context_budget or 0),
            "fill": float(result.fill or 0.0),
            "cost": TurnService._safe_claim_float(result.cost),
            "cost_breakdown": list(result.cost_breakdown or []),
        }

    def _claim_or_replay_turn(
        self,
        *,
        session_id: str,
        idempotency_key: str,
        req_hash: str,
    ) -> TurnResult | None:
        """Begin claim or return replay / raise conflict|in_progress.

        Returns None when this caller owns a fresh (or refreshed) in_flight claim.
        """
        key = normalize_idempotency_key(idempotency_key)
        if not key:
            return None
        sid = (session_id or "").strip()
        claim = TurnIdempotencyClaim.begin(
            session_id=sid, key=key, request_hash=req_hash
        )
        won = self._session.try_begin_turn_claim(claim)
        if won:
            return None

        existing = self._session.get_turn_claim(sid, key)
        if existing is None:
            # Rare race: conflict without readable doc — treat as in progress.
            raise TurnInProgressError(sid, key)

        if existing.request_hash and existing.request_hash != req_hash:
            raise IdempotencyConflictError(sid, key)

        if existing.status == "complete":
            return self._turn_result_from_claim_response(
                existing.response, session_id=sid
            )

        ttl = float(getattr(self._settings, "resume_claim_ttl_seconds", 300) or 300)
        if existing.status == "in_flight" and not existing.is_expired(ttl):
            raise TurnInProgressError(sid, key)

        # Expired in_flight: take over and re-run (documented rare window).
        self._session.refresh_turn_claim_in_flight(
            sid, key, request_hash=req_hash
        )
        return None

    def handle(
        self,
        text: str,
        session_id: str | None = None,
        *,
        user_id: str | None = None,
        approval_mode: ApprovalMode | str | None = None,
        locale: str | None = None,
        mcp_tools: dict[str, list[str] | str] | str | None = None,
        mcp_headers: dict[str, str] | None = None,
        interrupted: bool = False,
        speak: bool = True,
        max_llm_calls: int | None = None,
        bridges: Any | None = None,
        hooks_enabled: bool | None = None,
        llm: Any | None = None,
        system_prompt: str | None = None,
        attachments: list[TurnAttachment] | list[dict[str, Any]] | None = None,
        idempotency_key: str | None = None,
        on_status: StatusEmitter | None = None,
        on_token: TokenEmitter | None = None,
        on_token_clear: ClearEmitter | None = None,
        on_usage: UsageEmitter | None = None,
        on_checkpoint: CheckpointEmitter | None = None,
        on_audio_start: AudioStartEmitter | None = None,
        on_audio_chunk: AudioChunkEmitter | None = None,
        on_audio_end: AudioEndEmitter | None = None,
        on_audio_abort: AudioAbortEmitter | None = None,
        on_confirmation: Callable[[dict[str, Any]], None] | None = None,
    ) -> TurnResult:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        turn_attachments = normalize_attachments(attachments)
        user_text = merge_user_text_with_attachments(text, turn_attachments)
        if not user_text:
            return _apply_usage(TurnResult(
                reply=t("empty_utterance", locale),
                session_id=sid,
            ))

        idem_key = normalize_idempotency_key(idempotency_key)
        req_hash = ""
        if idem_key:
            req_hash = idem_request_hash(
                text=text or "",
                attachments=[
                    a.to_public_dict() if hasattr(a, "to_public_dict") else a
                    for a in turn_attachments
                ],
                mcp_tools=mcp_tools,
                bridges=bridges,
                hooks_enabled=hooks_enabled,
                max_llm_calls=max_llm_calls,
                approval_mode=approval_mode,
                locale=locale,
                interrupted=interrupted,
                user_id=user_id or "",
            )
            replay = self._claim_or_replay_turn(
                session_id=sid,
                idempotency_key=idem_key,
                req_hash=req_hash,
            )
            if replay is not None:
                return _apply_usage(replay)

        cfg = self._session.get_session_config(sid)
        effective_bridges = resolve_bridges(
            None,
            None if cfg is None else cfg.bridges,
            bridges,
        )
        if hooks_enabled is None:
            hooks_on = True if cfg is None else bool(cfg.hooks_enabled)
        else:
            hooks_on = bool(hooks_enabled)
        if max_llm_calls is not None:
            turns_cap: int | None = int(max_llm_calls)
        elif cfg is not None and int(cfg.max_llm_calls or 0) > 0:
            turns_cap = int(cfg.max_llm_calls)
        else:
            turns_cap = int(DEFAULT_MAX_LLM_CALLS)
        scope = make_turn_scope(
            session_id=sid,
            user_id=user_id or "",
            approval_mode=approval_mode,
            locale=locale,
            mcp_tools=mcp_tools,
            bound_mcp_tools=(
                None if cfg is None else getattr(cfg, "bound_mcp_tools", None)
            ),
            mcp_headers=dict(mcp_headers or {}),
            mcp_servers=self._session.get_mcp_servers(sid),
            memory_enabled=True if cfg is None else bool(cfg.memory_enabled),
            ltm_enabled=True if cfg is None else bool(cfg.ltm_enabled),
            bridges=effective_bridges,
            hooks_enabled=hooks_on,
            max_llm_calls=turns_cap,
            llm=llm,
            system_prompt=system_prompt,
        )
        status_token = status_emitter.set(on_status)
        tok_token = token_emitter.set(on_token)
        clear_token = token_clear_emitter.set(on_token_clear)
        usage_token = usage_emitter.set(on_usage)
        meter_token = bind_turn_usage(TurnUsageMeter())
        ckpt_token = checkpoint_emitter.set(on_checkpoint)
        mid_token = bind_mid_turn_gate(self._bind_mid_turn_gate(sid))
        astart = audio_start_emitter.set(on_audio_start)
        achunk = audio_chunk_emitter.set(on_audio_chunk)
        aend = audio_end_emitter.set(on_audio_end)
        aabort = audio_abort_emitter.set(on_audio_abort)
        speak_token = tts_enabled.set(bool(speak))
        hook_args = TurnHookArgs(
            session_id=sid,
            user_id=scope.user_id,
            user_text=user_text,
        )
        if scope.hooks_enabled:
            patch = run_before_turn(self._hooks, hook_args)
            if patch.user_text is not None:
                user_text = (patch.user_text or "").strip() or user_text
                hook_args = TurnHookArgs(
                    session_id=sid,
                    user_id=scope.user_id,
                    user_text=user_text,
                )
        else:
            patch = BeforeTurnPatch()
        patch_token = bind_active_patch(patch)
        try:
            with bind_turn_scope(scope):
                # New user text while paused → supersede pending confirmation.
                self._session.supersede_if_pending(sid)

                visible_n = self._session.visible_message_count(sid)
                cfg = self._session.get_session_config(sid)
                max_msgs = (
                    MAX_VISIBLE_MESSAGES
                    if cfg is None
                    else min(int(cfg.max_messages), MAX_VISIBLE_MESSAGES)
                )
                max_msgs = max(1, max_msgs)
                if visible_n >= max_msgs:
                    raise ValueError(
                        f"session history full ({visible_n}/{max_msgs} "
                        "user+assistant messages); start a new session"
                    )

                # Turn root span covers pre_turn + graph so bridge nests in Phoenix.
                with observe_turn(
                    session_id=sid,
                    user_text=user_text,
                    user_id=scope.user_id,
                    turn_config=scope.for_trace(),
                ) as turn_obs:
                    # Prep floors once when any bridge needs packed context.
                    if scope.bridges.any_active():
                        self._prepare_bridge_context(
                            sid, user_text, user_id=scope.user_id
                        )

                    patch, abort_reply = self._run_pre_turn_bridge(
                        scope=scope,
                        user_text=user_text,
                        patch=patch,
                    )
                    # Re-bind patch after pre_turn may have extended it.
                    reset_active_patch(patch_token)
                    patch_token = bind_active_patch(patch)

                    if abort_reply is not None:
                        # Opted-in bridge rows only flush if we commit; abort commits notice.
                        turn_id = self._session.commit_turn(
                            sid,
                            user_id=scope.user_id,
                            user_text=user_text,
                            assistant_text=abort_reply,
                            messages=[],
                            reply=abort_reply,
                            turn_out={
                                "reply": abort_reply,
                                "messages": [],
                                "mcp_tools": {
                                    k: list(v) for k, v in scope.mcp_tools.items()
                                },
                                "mcp_auth": bool(scope.mcp_headers),
                            },
                            interrupted=interrupted,
                            extra_history_rows=self._bridge_extra_history_rows(),
                        )
                        result = TurnResult(
                            reply=abort_reply, session_id=sid, turn_id=turn_id or ""
                        )
                        if scope.hooks_enabled:
                            run_after_turn(self._hooks, hook_args, result)
                        result = _apply_usage(result)
                        if idem_key:
                            self._session.complete_turn_claim(
                                sid,
                                idem_key,
                                request_hash=req_hash,
                                response=self._turn_result_to_claim_response(result),
                            )
                        return result

                    try:
                        with bind_turn_cancel(sid):
                            reply, turn_out = self._graph.run(
                                sid,
                                user_text,
                                user_id=scope.user_id,
                                max_llm_calls=scope.max_llm_calls,
                                obs_config=turn_obs,
                            )
                    except TurnCancelled:
                        stop_active_bridge()
                        from harness.runtime import emit_token_clear

                        emit_token_clear()
                        turn_id = self._session.commit_turn(
                            sid,
                            user_id=scope.user_id,
                            user_text=user_text,
                            assistant_text="",
                            tool_rows=[],
                            reply="",
                            turn_out=None,
                            interrupted=True,
                            extra_history_rows=self._bridge_extra_history_rows(),
                        )
                        result = TurnResult(
                            reply="",
                            session_id=sid,
                            status=CheckpointStatus.CANCELLED,
                            turn_id=turn_id or "",
                        )
                        if scope.hooks_enabled:
                            run_after_turn(self._hooks, hook_args, result)
                        result = _apply_usage(result)
                        if idem_key:
                            self._session.complete_turn_claim(
                                sid,
                                idem_key,
                                request_hash=req_hash,
                                response=self._turn_result_to_claim_response(result),
                            )
                        return result
                    except Exception:
                        stop_active_bridge()
                        raise
                    turn_out = {
                        **turn_out,
                        "mcp_tools": {k: list(v) for k, v in scope.mcp_tools.items()},
                        "mcp_auth": bool(scope.mcp_headers),
                    }
                    paused = self._persist_awaiting(
                        sid=sid,
                        user_id=scope.user_id,
                        user_text=user_text,
                        turn_out=turn_out,
                        approval_mode=scope.approval_mode,
                        on_confirmation=on_confirmation,
                    )
                    if paused is not None:
                        if scope.hooks_enabled:
                            run_after_turn(self._hooks, hook_args, paused)
                        paused = _apply_usage(paused)
                        if idem_key:
                            self._session.complete_turn_claim(
                                sid,
                                idem_key,
                                request_hash=req_hash,
                                response=self._turn_result_to_claim_response(paused),
                            )
                        return paused

                    turn_id = self._session.commit_turn(
                        sid,
                        user_id=scope.user_id,
                        user_text=user_text,
                        assistant_text=reply or "",
                        messages=turn_out.get("messages") or [],
                        reply=reply or "",
                        turn_out=turn_out,
                        interrupted=interrupted,
                        extra_history_rows=self._bridge_extra_history_rows(),
                    )
                    result = TurnResult(
                        reply=reply or "", session_id=sid, turn_id=turn_id or ""
                    )
                    if scope.hooks_enabled:
                        run_after_turn(self._hooks, hook_args, result)
                    result = _apply_usage(result)
                    if idem_key:
                        self._session.complete_turn_claim(
                            sid,
                            idem_key,
                            request_hash=req_hash,
                            response=self._turn_result_to_claim_response(result),
                        )
                    return result
        finally:
            stop_active_bridge()
            reset_active_patch(patch_token)
            tts_enabled.reset(speak_token)
            audio_abort_emitter.reset(aabort)
            audio_end_emitter.reset(aend)
            audio_chunk_emitter.reset(achunk)
            audio_start_emitter.reset(astart)
            reset_mid_turn_gate(mid_token)
            checkpoint_emitter.reset(ckpt_token)
            reset_turn_usage(meter_token)
            usage_emitter.reset(usage_token)
            token_clear_emitter.reset(clear_token)
            token_emitter.reset(tok_token)
            status_emitter.reset(status_token)


    def _persist_awaiting(
        self,
        *,
        sid: str,
        user_id: str,
        user_text: str,
        turn_out: dict[str, Any],
        approval_mode: ApprovalMode | str,
        on_confirmation: Callable[[dict[str, Any]], None] | None = None,
        timed_out: bool = False,
        timeout_message: str = "",
    ) -> TurnResult | None:
        """Persist awaiting checkpoint when turn_out asks for confirmation."""
        if turn_out.get("status") != CheckpointStatus.AWAITING_CONFIRMATION:
            return None
        pending = PendingConfirmation.from_dict(turn_out.get("pending") or {})
        if pending is None:
            from harness.hitl import ToolCategory

            pending = PendingConfirmation.create(
                server="",
                tool_name="",
                arguments={},
                category=ToolCategory.UNKNOWN,
            )
        self._session.begin_confirmation(
            sid,
            user_id=user_id,
            user_text=user_text,
            pending=pending,
            turn_out=turn_out,
            messages=turn_out.get("messages") or [],
            approval_mode=approval_mode,
        )
        if on_confirmation is not None:
            try:
                on_confirmation(pending.to_dict())
            except Exception:  # noqa: BLE001
                logger.exception("on_confirmation failed")
        return TurnResult(
            reply="",
            session_id=sid,
            status=CheckpointStatus.AWAITING_CONFIRMATION,
            confirmation_id=pending.confirmation_id,
            pending=pending.to_dict(),
            timed_out=timed_out,
            timeout_message=timeout_message,
        )

    def validate_resume_arguments(
        self,
        session_id: str,
        confirmation_id: str,
        arguments: dict[str, Any],
    ) -> None:
        """Validate override args against pending tool inputSchema. Raise ValueError."""
        from harness.tools.mcp_client import McpClient

        loaded = self._session.resolve_awaiting_confirmation(
            session_id, confirmation_id
        )
        if loaded is None:
            raise ValueError("No pending confirmation to resume.")
        _, pending = loaded
        # Outside turn scope — use this session's MCP registry, not defaults.
        McpClient(
            servers=self._session.get_mcp_servers(session_id)
        ).validate_tool_arguments(
            pending.server, pending.tool_name, arguments
        )

    def resume(
        self,
        session_id: str,
        confirmation_id: str,
        *,
        decision: str,
        reject_reason: str | None = None,
        mcp_headers: dict[str, str] | None = None,
        arguments: dict[str, Any] | None = None,
        speak: bool = True,
        llm: Any | None = None,
        on_status: StatusEmitter | None = None,
        on_token: TokenEmitter | None = None,
        on_token_clear: ClearEmitter | None = None,
        on_usage: UsageEmitter | None = None,
        on_checkpoint: CheckpointEmitter | None = None,
        on_audio_start: AudioStartEmitter | None = None,
        on_audio_chunk: AudioChunkEmitter | None = None,
        on_audio_end: AudioEndEmitter | None = None,
        on_audio_abort: AudioAbortEmitter | None = None,
    ) -> TurnResult:
        """Resume a paused confirmation.

        Checkpoint status is the outcome authority (complete / superseded /
        awaiting). ResumeClaim is only a create-only lock against concurrent
        approve/reject; it never alone decides success.
        """
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        if not sid or not cid:
            return _apply_usage(TurnResult(
                reply="No pending confirmation to resume.",
                session_id=sid or str(uuid.uuid4()),
            ))

        # Outcome authority: checkpoint for this confirmation_id.
        snap = self._session.get_confirmation_checkpoint(sid, cid)
        claim = self._session.get_resume_claim(cid)
        if snap is None and claim is None:
            return _apply_usage(TurnResult(
                reply="No pending confirmation to resume.",
                session_id=sid,
            ))

        status = str((snap or {}).get("status") or "")
        if status == str(CheckpointStatus.COMPLETE):
            return _apply_usage(TurnResult(
                reply=str((snap or {}).get("reply") or ""),
                session_id=sid,
                confirmation_id=cid,
            ))
        if status == str(CheckpointStatus.SUPERSEDED):
            return _apply_usage(TurnResult(
                reply="Confirmation was superseded by a newer turn.",
                session_id=sid,
                confirmation_id=cid,
            ))

        loaded = self._session.resolve_awaiting_confirmation(sid, cid)
        if loaded is None:
            if claim is not None:
                return _apply_usage(TurnResult(
                    reply="Confirmation resume already in progress.",
                    session_id=sid,
                    confirmation_id=cid,
                ))
            return _apply_usage(TurnResult(
                reply="No pending confirmation to resume.",
                session_id=sid,
            ))
        base, pending = loaded

        dec = (decision or "").strip().lower()
        if dec == "approve" and bool(base.get("mcp_auth")):
            if not (mcp_headers or {}):
                raise ValueError(
                    "MCP credentials must be re-sent to resume this confirmation"
                )

        # None or {} → keep pending args (Nest often sends {}).
        # Non-empty dict → full override, validated before claim.
        override = isinstance(arguments, dict) and bool(arguments)
        call_args = dict(arguments) if override else dict(pending.arguments)
        if dec == "approve" and override:
            # Validate before claim so bad args never consume the resume lock.
            from harness.tools.mcp_client import McpClient

            McpClient(
                servers=self._session.get_mcp_servers(sid)
            ).validate_tool_arguments(
                pending.server, pending.tool_name, call_args
            )

        ttl = float(self._settings.resume_claim_ttl_seconds)
        won = self._session.try_claim_resume(cid, sid)
        if not won:
            # Lost the lock: prefer checkpoint outcome, then expired-claim
            # timeout synthesis, else "in progress".
            claim = self._session.get_resume_claim(cid) or claim
            snap2 = self._session.get_confirmation_checkpoint(sid, cid) or snap
            if str((snap2 or {}).get("status") or "") == str(
                CheckpointStatus.COMPLETE
            ):
                return _apply_usage(TurnResult(
                    reply=str((snap2 or {}).get("reply") or ""),
                    session_id=sid,
                    confirmation_id=cid,
                ))
            if claim is not None and claim.is_expired(ttl):
                timeout_payload = ResumeClaim.timed_out_tool_payload()
                timeout_msg = json.loads(timeout_payload).get("message") or ""
                return self._finish_resume_with_tool_out(
                    sid=sid,
                    cid=cid,
                    base=base,
                    pending=pending,
                    tool_out=timeout_payload,
                    mcp_headers=mcp_headers,
                    speak=speak,
                    llm=llm,
                    timed_out=True,
                    timeout_message=str(timeout_msg),
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_usage=on_usage,
                    on_checkpoint=on_checkpoint,
                    on_audio_start=on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                    on_audio_end=on_audio_end,
                    on_audio_abort=on_audio_abort,
                )
            return _apply_usage(TurnResult(
                reply="Confirmation resume already in progress.",
                session_id=sid,
                confirmation_id=cid,
            ))

        if dec == "approve":
            try:
                # Resume runs outside the original turn scope; build a client
                # from this session's MCP registry (and optional re-sent creds).
                from harness.tools.mcp_client import McpClient

                tool_out = McpClient(
                    servers=self._session.get_mcp_servers(sid),
                    headers=dict(mcp_headers or {}),
                ).call_tool(
                    pending.server,
                    pending.tool_name,
                    call_args,
                )
            except Exception as exc:  # noqa: BLE001
                tool_out = json.dumps({"ok": False, "error": str(exc)})
        else:
            reason = (reject_reason or "").strip() or "user rejected"
            tool_out = json.dumps(
                {
                    "ok": False,
                    "error": "USER_REJECTED",
                    "reason": reason,
                }
            )

        return self._finish_resume_with_tool_out(
            sid=sid,
            cid=cid,
            base=base,
            pending=pending,
            tool_out=tool_out,
            mcp_headers=mcp_headers,
            speak=speak,
                    llm=llm,
            timed_out=False,
            timeout_message="",
            on_status=on_status,
            on_token=on_token,
            on_token_clear=on_token_clear,
            on_usage=on_usage,
            on_checkpoint=on_checkpoint,
            on_audio_start=on_audio_start,
            on_audio_chunk=on_audio_chunk,
            on_audio_end=on_audio_end,
            on_audio_abort=on_audio_abort,
        )

    def _finish_resume_with_tool_out(
        self,
        *,
        sid: str,
        cid: str,
        base: dict[str, Any],
        pending: PendingConfirmation,
        tool_out: str,
        mcp_headers: dict[str, str] | None,
        speak: bool,
        timed_out: bool,
        timeout_message: str,
        llm: Any | None = None,
        on_status: StatusEmitter | None,
        on_token: TokenEmitter | None,
        on_token_clear: ClearEmitter | None,
        on_usage: UsageEmitter | None,
        on_checkpoint: CheckpointEmitter | None,
        on_audio_start: AudioStartEmitter | None,
        on_audio_chunk: AudioChunkEmitter | None,
        on_audio_end: AudioEndEmitter | None,
        on_audio_abort: AudioAbortEmitter | None,
    ) -> TurnResult:
        user_id = str(base.get("user_id") or "")
        user_text = str(base.get("user_text") or "")
        approval_mode = str(base.get("approval_mode") or ApprovalMode.CONFIRM)
        cfg = self._session.get_session_config(sid)
        scope = make_turn_scope(
            session_id=sid,
            user_id=user_id,
            approval_mode=approval_mode,
            locale=str(base.get("locale") or "") or None,
            mcp_tools=base.get("mcp_tools"),
            bound_mcp_tools=(
                None if cfg is None else getattr(cfg, "bound_mcp_tools", None)
            ),
            mcp_headers=dict(mcp_headers or {}),
            mcp_servers=self._session.get_mcp_servers(sid),
            memory_enabled=True if cfg is None else bool(cfg.memory_enabled),
            ltm_enabled=True if cfg is None else bool(cfg.ltm_enabled),
            bridges=None if cfg is None else cfg.bridges,
            hooks_enabled=True if cfg is None else bool(cfg.hooks_enabled),
            max_llm_calls=(
                int(cfg.max_llm_calls)
                if cfg is not None and int(cfg.max_llm_calls or 0) > 0
                else None
            ),
            llm=llm,
        )

        status_token = status_emitter.set(on_status)
        tok_token = token_emitter.set(on_token)
        clear_token = token_clear_emitter.set(on_token_clear)
        usage_token = usage_emitter.set(on_usage)
        meter_token = bind_turn_usage(TurnUsageMeter())
        ckpt_token = checkpoint_emitter.set(on_checkpoint)
        mid_token = bind_mid_turn_gate(self._bind_mid_turn_gate(sid))
        astart = audio_start_emitter.set(on_audio_start)
        achunk = audio_chunk_emitter.set(on_audio_chunk)
        aend = audio_end_emitter.set(on_audio_end)
        aabort = audio_abort_emitter.set(on_audio_abort)
        speak_token = tts_enabled.set(bool(speak))
        try:
            with bind_turn_scope(scope):
                if timed_out and on_status is not None:
                    try:
                        on_status(
                            timeout_message
                            or "Action timed out — please verify before retrying."
                        )
                    except Exception:  # noqa: BLE001
                        logger.exception("on_status timed_out notify failed")

                from harness.tool_call_ids import normalize_tool_call_id

                tool_message = ToolMessage(
                    content=tool_out,
                    tool_call_id=normalize_tool_call_id(
                        pending.tool_call_id or pending.call_id or "unknown"
                    )
                    or "unknown",
                    name="call_mcp_tool",
                )
                try:
                    messages = messages_from_dict(
                        json.loads(base.get("messages_json") or "[]")
                    )
                except Exception:  # noqa: BLE001
                    messages = []

                reply, turn_out = self._graph.continue_after_tool_result(
                    session_id=sid,
                    user_text=user_text,
                    user_id=scope.user_id,
                    turn_modules=base,
                    messages=messages,
                    tool_message=tool_message,
                )
                turn_out = {
                    **turn_out,
                    "mcp_tools": {
                        k: list(v) for k, v in scope.mcp_tools.items()
                    },
                    "mcp_auth": bool(scope.mcp_headers),
                }
                # If continue pauses again, mark prior cid complete first so the
                # new awaiting snapshot is session-latest (append-only store).
                if turn_out.get("status") == CheckpointStatus.AWAITING_CONFIRMATION:
                    self._session.resolve_confirmation_checkpoint(
                        sid,
                        base=base,
                        status=CheckpointStatus.COMPLETE,
                        reply="",
                        turn_out=turn_out,
                    )
                paused = self._persist_awaiting(
                    sid=sid,
                    user_id=scope.user_id,
                    user_text=user_text,
                    turn_out=turn_out,
                    approval_mode=scope.approval_mode,
                    timed_out=timed_out,
                    timeout_message=timeout_message,
                )
                if paused is not None:
                    return _apply_usage(paused)

                turn_id = self._session.commit_turn(
                    sid,
                    user_id=scope.user_id,
                    user_text=user_text,
                    assistant_text=reply or "",
                    messages=turn_out.get("messages") or [],
                    reply=reply or "",
                    turn_out=turn_out,
                    extra_history_rows=self._bridge_extra_history_rows(),
                )
                self._session.resolve_confirmation_checkpoint(
                    sid,
                    base=base,
                    status=CheckpointStatus.COMPLETE,
                    reply=reply or "",
                    turn_out=turn_out,
                )
            return _apply_usage(TurnResult(
                reply=reply or "",
                session_id=sid,
                confirmation_id=cid,
                timed_out=timed_out,
                timeout_message=timeout_message,
                turn_id=turn_id or "",
            ))
        finally:
            tts_enabled.reset(speak_token)
            audio_abort_emitter.reset(aabort)
            audio_end_emitter.reset(aend)
            audio_chunk_emitter.reset(achunk)
            audio_start_emitter.reset(astart)
            reset_mid_turn_gate(mid_token)
            checkpoint_emitter.reset(ckpt_token)
            reset_turn_usage(meter_token)
            usage_emitter.reset(usage_token)
            token_clear_emitter.reset(clear_token)
            token_emitter.reset(tok_token)
            status_emitter.reset(status_token)


_service: TurnService | None = None


def get_turn_service() -> TurnService:
    global _service
    if _service is None:
        _service = TurnService()
    return _service


def handle_turn(
    text: str,
    session_id: str | None = None,
    *,
    user_id: str | None = None,
    approval_mode: ApprovalMode | str | None = None,
    locale: str | None = None,
    mcp_tools: dict[str, list[str] | str] | str | None = None,
    mcp_headers: dict[str, str] | None = None,
    interrupted: bool = False,
    speak: bool = True,
    max_llm_calls: int | None = None,
    bridges: Any | None = None,
    hooks_enabled: bool | None = None,
    llm: Any | None = None,
    system_prompt: str | None = None,
    attachments: list[TurnAttachment] | list[dict[str, Any]] | None = None,
    idempotency_key: str | None = None,
    on_status: StatusEmitter | None = None,
    on_token: TokenEmitter | None = None,
    on_token_clear: ClearEmitter | None = None,
    on_usage: UsageEmitter | None = None,
    on_checkpoint: CheckpointEmitter | None = None,
    on_audio_start: AudioStartEmitter | None = None,
    on_audio_chunk: AudioChunkEmitter | None = None,
    on_audio_end: AudioEndEmitter | None = None,
    on_audio_abort: AudioAbortEmitter | None = None,
    on_confirmation: Callable[[dict[str, Any]], None] | None = None,
) -> TurnResult:
    return get_turn_service().handle(
        text,
        session_id,
        user_id=user_id,
        approval_mode=approval_mode,
        locale=locale,
        mcp_tools=mcp_tools,
        mcp_headers=mcp_headers,
        interrupted=interrupted,
        speak=speak,
        max_llm_calls=max_llm_calls,
        bridges=bridges,
        hooks_enabled=hooks_enabled,
        llm=llm,
        system_prompt=system_prompt,
        attachments=attachments,
        idempotency_key=idempotency_key,
        on_status=on_status,
        on_token=on_token,
        on_token_clear=on_token_clear,
        on_usage=on_usage,
        on_checkpoint=on_checkpoint,
        on_audio_start=on_audio_start,
        on_audio_chunk=on_audio_chunk,
        on_audio_end=on_audio_end,
        on_audio_abort=on_audio_abort,
        on_confirmation=on_confirmation,
    )
