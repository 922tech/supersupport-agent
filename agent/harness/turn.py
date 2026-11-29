from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import ToolMessage, messages_from_dict

from harness.config import MAX_VISIBLE_MESSAGES, get_settings
from harness.enums import ApprovalMode, CheckpointStatus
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
from harness.session import HarnessSession, get_harness_session
from harness.turn_scope import bind_turn_scope, make_turn_scope
from harness.hooks import (
    BeforeTurnPatch,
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
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0
    fill: float = 0.0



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
        max_turns: int | None = None,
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
        user_text = (text or "").strip()
        if not user_text:
            return _apply_usage(TurnResult(
                reply=t("empty_utterance", locale),
                session_id=sid,
            ))

        cfg = self._session.get_session_config(sid)
        scope = make_turn_scope(
            session_id=sid,
            user_id=user_id or "",
            approval_mode=approval_mode,
            locale=locale,
            mcp_tools=mcp_tools,
            mcp_headers=dict(mcp_headers or {}),
            mcp_servers=self._session.get_mcp_servers(sid),
            memory_enabled=True if cfg is None else bool(cfg.memory_enabled),
            ltm_enabled=True if cfg is None else bool(cfg.ltm_enabled),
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
        patch = run_before_turn(self._hooks, hook_args)
        if patch.user_text is not None:
            user_text = (patch.user_text or "").strip() or user_text
            hook_args = TurnHookArgs(
                session_id=sid,
                user_id=scope.user_id,
                user_text=user_text,
            )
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

                reply, turn_out = self._graph.run(
                    sid, user_text, user_id=scope.user_id, max_turns=max_turns
                )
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
                    run_after_turn(self._hooks, hook_args, paused)
                    return _apply_usage(paused)

                self._session.commit_turn(
                    sid,
                    user_id=scope.user_id,
                    user_text=user_text,
                    assistant_text=reply or "",
                    messages=turn_out.get("messages") or [],
                    reply=reply or "",
                    turn_out=turn_out,
                    interrupted=interrupted,
                )
                result = TurnResult(reply=reply or "", session_id=sid)
                run_after_turn(self._hooks, hook_args, result)
                return _apply_usage(result)
        finally:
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
            mcp_headers=dict(mcp_headers or {}),
            mcp_servers=self._session.get_mcp_servers(sid),
            memory_enabled=True if cfg is None else bool(cfg.memory_enabled),
            ltm_enabled=True if cfg is None else bool(cfg.ltm_enabled),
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

                tool_message = ToolMessage(
                    content=tool_out,
                    tool_call_id=pending.tool_call_id
                    or pending.call_id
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

                self._session.commit_turn(
                    sid,
                    user_id=scope.user_id,
                    user_text=user_text,
                    assistant_text=reply or "",
                    messages=turn_out.get("messages") or [],
                    reply=reply or "",
                    turn_out=turn_out,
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
    max_turns: int | None = None,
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
        max_turns=max_turns,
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
