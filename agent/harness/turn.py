from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import ToolMessage, messages_from_dict

from harness.cipher import decrypt_mcp_credentials
from harness.config import get_settings
from harness.enums import ApprovalMode, CheckpointStatus
from harness.graph import SupportAgentGraph
from harness.hitl import PendingConfirmation
from harness.i18n import t
from harness.mcp_client import get_mcp_client
from harness.runtime import (
    tts_enabled,
    audio_abort_emitter,
    audio_chunk_emitter,
    audio_end_emitter,
    audio_start_emitter,
    status_emitter,
    token_clear_emitter,
    token_emitter,
)
from harness.session import HarnessSession, get_harness_session
from harness.turn_scope import bind_turn_scope, make_turn_scope

logger = logging.getLogger(__name__)


def _headers_from_encrypted(
    mcp_key_alias: str | None,
    mcp_credentials: str | None,
) -> dict[str, str]:
    alias = (mcp_key_alias or "").strip()
    creds = (mcp_credentials or "").strip()
    if not alias and not creds:
        return {}
    if not alias or not creds:
        raise ValueError(
            "mcp_key_alias and mcp_credentials must be sent together"
        )
    return decrypt_mcp_credentials(alias, creds)


@dataclass
class TurnResult:
    reply: str
    session_id: str
    status: CheckpointStatus = CheckpointStatus.COMPLETE
    confirmation_id: str = ""
    pending: dict[str, Any] = field(default_factory=dict)


class TurnService:
    """API-facing entry for a LangGraph user turn (persist via HarnessSession)."""

    def __init__(
        self,
        session: HarnessSession | None = None,
        graph: SupportAgentGraph | None = None,
    ) -> None:
        self._session = session or get_harness_session()
        self._graph = graph or SupportAgentGraph(
            history=self._session.history,
            memory=self._session.memory,
            ltm=self._session.ltm,
            checkpoint=self._session.checkpoint,
        )
        self._settings = get_settings()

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

    def list_history(self, session_id: str):
        return self._session.list_history(session_id)

    def handle(
        self,
        text: str,
        session_id: str | None = None,
        *,
        user_id: str | None = None,
        approval_mode: ApprovalMode | str | None = None,
        locale: str | None = None,
        mcp_tools: dict[str, list[str] | str] | str | None = None,
        mcp_key_alias: str | None = None,
        mcp_credentials: str | None = None,
        interrupted: bool = False,
        speak: bool = True,
        on_status=None,
        on_token=None,
        on_token_clear=None,
        on_audio_start=None,
        on_audio_chunk=None,
        on_audio_end=None,
        on_audio_abort=None,
        on_confirmation=None,
    ) -> TurnResult:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        user_text = (text or "").strip()
        if not user_text:
            return TurnResult(
                reply=t("empty_utterance", locale),
                session_id=sid,
            )

        scope = make_turn_scope(
            session_id=sid,
            user_id=user_id or "",
            approval_mode=approval_mode,
            locale=locale,
            mcp_tools=mcp_tools,
            mcp_headers=_headers_from_encrypted(
                mcp_key_alias, mcp_credentials
            ),
            mcp_servers=self._session.get_mcp_servers(sid),
        )
        status_token = status_emitter.set(on_status)
        tok_token = token_emitter.set(on_token)
        clear_token = token_clear_emitter.set(on_token_clear)
        astart = audio_start_emitter.set(on_audio_start)
        achunk = audio_chunk_emitter.set(on_audio_chunk)
        aend = audio_end_emitter.set(on_audio_end)
        aabort = audio_abort_emitter.set(on_audio_abort)
        speak_token = tts_enabled.set(bool(speak))
        try:
            with bind_turn_scope(scope):
                # New user text while paused → supersede pending confirmation.
                self._session.supersede_if_pending(sid)

                reply, turn_out = self._graph.run(
                    sid, user_text, user_id=scope.user_id
                )
                turn_out = {
                    **turn_out,
                    "mcp_tools": {k: list(v) for k, v in scope.mcp_tools.items()},
                    "mcp_auth": bool(scope.mcp_headers),
                }
                if turn_out.get("status") == CheckpointStatus.AWAITING_CONFIRMATION:
                    pending = PendingConfirmation.from_dict(
                        turn_out.get("pending") or {}
                    )
                    if pending is None:
                        from harness.hitl import ToolCategory

                        pending = PendingConfirmation.create(
                            server="",
                            tool_name="",
                            arguments={},
                            category=ToolCategory.UNKNOWN,
                        )
                    cid = self._session.begin_confirmation(
                        sid,
                        user_id=scope.user_id,
                        user_text=user_text,
                        pending=pending,
                        turn_out=turn_out,
                        messages=turn_out.get("messages") or [],
                        approval_mode=scope.approval_mode,
                    )
                    _ = cid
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
                    )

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
            return TurnResult(reply=reply or "", session_id=sid)
        finally:
            tts_enabled.reset(speak_token)
            audio_abort_emitter.reset(aabort)
            audio_end_emitter.reset(aend)
            audio_chunk_emitter.reset(achunk)
            audio_start_emitter.reset(astart)
            token_clear_emitter.reset(clear_token)
            token_emitter.reset(tok_token)
            status_emitter.reset(status_token)

    def resume(
        self,
        session_id: str,
        confirmation_id: str,
        *,
        decision: str,
        reject_reason: str | None = None,
        mcp_key_alias: str | None = None,
        mcp_credentials: str | None = None,
        speak: bool = True,
        on_status=None,
        on_token=None,
        on_token_clear=None,
        on_audio_start=None,
        on_audio_chunk=None,
        on_audio_end=None,
        on_audio_abort=None,
    ) -> TurnResult:
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        loaded = self._session.get_pending_confirmation(sid, cid)
        if loaded is None:
            return TurnResult(
                reply="No pending confirmation to resume.",
                session_id=sid or str(uuid.uuid4()),
            )
        base, pending = loaded
        user_id = str(base.get("user_id") or "")
        user_text = str(base.get("user_text") or "")
        approval_mode = str(base.get("approval_mode") or ApprovalMode.CONFIRM)
        scope = make_turn_scope(
            session_id=sid,
            user_id=user_id,
            approval_mode=approval_mode,
            locale=str(base.get("locale") or "") or None,
            mcp_tools=base.get("mcp_tools"),
            mcp_headers=_headers_from_encrypted(
                mcp_key_alias, mcp_credentials
            ),
            mcp_servers=self._session.get_mcp_servers(sid),
        )

        status_token = status_emitter.set(on_status)
        tok_token = token_emitter.set(on_token)
        clear_token = token_clear_emitter.set(on_token_clear)
        astart = audio_start_emitter.set(on_audio_start)
        achunk = audio_chunk_emitter.set(on_audio_chunk)
        aend = audio_end_emitter.set(on_audio_end)
        aabort = audio_abort_emitter.set(on_audio_abort)
        speak_token = tts_enabled.set(bool(speak))
        try:
            with bind_turn_scope(scope):
                dec = (decision or "").strip().lower()
                if dec == "approve":
                    if bool(base.get("mcp_auth")) and not scope.mcp_headers:
                        raise ValueError(
                            "mcp_key_alias and mcp_credentials must be "
                            "re-sent to resume this confirmation"
                        )
                    try:
                        tool_out = get_mcp_client().call_tool(
                            pending.server,
                            pending.tool_name,
                            pending.arguments,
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

                tool_message = ToolMessage(
                    content=tool_out,
                    tool_call_id=pending.tool_call_id or pending.call_id or "unknown",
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
                    "mcp_tools": {k: list(v) for k, v in scope.mcp_tools.items()},
                    "mcp_auth": bool(scope.mcp_headers),
                }
                if turn_out.get("status") == CheckpointStatus.AWAITING_CONFIRMATION:
                    # Nested confirmation — begin a new pause.
                    nested = PendingConfirmation.from_dict(
                        turn_out.get("pending") or {}
                    )
                    if nested is not None:
                        self._session.begin_confirmation(
                            sid,
                            user_id=scope.user_id,
                            user_text=user_text,
                            pending=nested,
                            turn_out=turn_out,
                            messages=turn_out.get("messages") or [],
                            approval_mode=scope.approval_mode,
                        )
                        return TurnResult(
                            reply="",
                            session_id=sid,
                            status=CheckpointStatus.AWAITING_CONFIRMATION,
                            confirmation_id=nested.confirmation_id,
                            pending=nested.to_dict(),
                        )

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
            return TurnResult(reply=reply or "", session_id=sid)
        finally:
            tts_enabled.reset(speak_token)
            audio_abort_emitter.reset(aabort)
            audio_end_emitter.reset(aend)
            audio_chunk_emitter.reset(achunk)
            audio_start_emitter.reset(astart)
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
    mcp_key_alias: str | None = None,
    mcp_credentials: str | None = None,
    interrupted: bool = False,
    speak: bool = True,
    on_status=None,
    on_token=None,
    on_token_clear=None,
    on_audio_start=None,
    on_audio_chunk=None,
    on_audio_end=None,
    on_audio_abort=None,
    on_confirmation=None,
) -> TurnResult:
    return get_turn_service().handle(
        text,
        session_id,
        user_id=user_id,
        approval_mode=approval_mode,
        locale=locale,
        mcp_tools=mcp_tools,
        mcp_key_alias=mcp_key_alias,
        mcp_credentials=mcp_credentials,
        interrupted=interrupted,
        speak=speak,
        on_status=on_status,
        on_token=on_token,
        on_token_clear=on_token_clear,
        on_audio_start=on_audio_start,
        on_audio_chunk=on_audio_chunk,
        on_audio_end=on_audio_end,
        on_audio_abort=on_audio_abort,
        on_confirmation=on_confirmation,
    )
