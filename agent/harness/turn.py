from __future__ import annotations

import json
import logging
import threading
import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from harness.checkpoint_worker import CheckpointJob, CheckpointPersistWorker
from harness.clients import get_checkpoint_repo, get_history_repo, get_ltm_repo
from harness.config import get_settings
from harness.graph import SupportAgentGraph
from harness.history_worker import HistoryJob, HistoryPersistWorker, HistoryRow
from harness.ltm_worker import LtmJob, LtmUpdateWorker
from harness.repos.checkpoint import CheckpointRepository
from harness.repos.history import HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.runtime import (
    tts_enabled,
    audio_abort_emitter,
    audio_chunk_emitter,
    audio_end_emitter,
    audio_start_emitter,
    current_session_id,
    current_user_id,
    status_emitter,
    token_clear_emitter,
    token_emitter,
)

logger = logging.getLogger(__name__)


class TurnService:
    """API-facing entry for a single user turn (history owned by harness)."""

    def __init__(
        self,
        graph: SupportAgentGraph | None = None,
        history: HistoryRepository | None = None,
        ltm: LongTermMemoryRepository | None = None,
        ltm_worker: LtmUpdateWorker | None = None,
        history_worker: HistoryPersistWorker | None = None,
        checkpoint: CheckpointRepository | None = None,
        checkpoint_worker: CheckpointPersistWorker | None = None,
    ) -> None:
        self._history = history or get_history_repo()
        self._ltm = ltm if ltm is not None else get_ltm_repo()
        self._checkpoint = checkpoint or get_checkpoint_repo()
        self._graph = graph or SupportAgentGraph(
            history=self._history,
            ltm=self._ltm,
            checkpoint=self._checkpoint,
        )
        self._ltm_worker = ltm_worker or LtmUpdateWorker(self._ltm)
        self._history_worker = history_worker or HistoryPersistWorker(self._history)
        self._checkpoint_worker = checkpoint_worker or CheckpointPersistWorker(
            self._checkpoint
        )
        self._settings = get_settings()

    def ensure_ready(self) -> None:
        # History + checkpoint indexes + workers only. mem0/OpenSearch heavy init
        # must not block Uvicorn "Waiting for application startup."
        self._history.ensure_ready()
        self._checkpoint.ensure_ready()
        self._ltm_worker.start()
        self._history_worker.start()
        self._checkpoint_worker.start()

        def _warmup() -> None:
            try:
                logger.info("background warmup: mem0 + graph starting")
                self._ltm.ensure_ready()
                self._graph.ensure_ready()
                logger.info("background warmup: ready")
            except Exception:
                logger.exception("background warmup failed")

        threading.Thread(target=_warmup, name="harness-warmup", daemon=True).start()

    def list_history(self, session_id: str):
        """Return ordered history messages for a session (no pagination yet)."""
        sid = (session_id or "").strip()
        if not sid:
            return []
        return self._history.list_session(sid)

    def handle(
        self,
        text: str,
        session_id: str | None = None,
        *,
        user_id: str | None = None,
        interrupted: bool = False,
        speak: bool = True,
        on_status=None,
        on_token=None,
        on_token_clear=None,
        on_audio_start=None,
        on_audio_chunk=None,
        on_audio_end=None,
        on_audio_abort=None,
    ) -> tuple[str, str]:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        user_text = (text or "").strip()
        if not user_text:
            return "I did not catch that. Could you say it again?", sid

        # Prefer Nest-authenticated user; fall back to env default for local/dev.
        user_id = (user_id or self._settings.ltm_user_id or "").strip()
        token = current_session_id.set(sid)
        user_token = current_user_id.set(user_id)
        status_token = status_emitter.set(on_status)
        tok_token = token_emitter.set(on_token)
        clear_token = token_clear_emitter.set(on_token_clear)
        astart = audio_start_emitter.set(on_audio_start)
        achunk = audio_chunk_emitter.set(on_audio_chunk)
        aend = audio_end_emitter.set(on_audio_end)
        aabort = audio_abort_emitter.set(on_audio_abort)
        speak_token = tts_enabled.set(bool(speak))
        try:
            reply, turn_out = self._graph.run(sid, user_text)

            # Outbox: history (user + tool trail + assistant) — non-blocking.
            rows = self._rows_from_turn(user_text, turn_out.get("messages") or [], reply)
            self._history_worker.enqueue(HistoryJob(session_id=sid, rows=rows))

            # Outbox: append-only checkpoint snapshot.
            snap = self._checkpoint_snapshot(sid, user_text, reply, turn_out)
            self._checkpoint_worker.enqueue(
                CheckpointJob(session_id=sid, snapshot=snap)
            )

            # Outbox: mem0 LTM (interrupt only logged; still enqueue).
            self._enqueue_ltm(
                sid,
                user_id,
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": reply or ""},
                ],
                interrupted=interrupted,
            )
            return reply, sid
        finally:
            tts_enabled.reset(speak_token)
            audio_abort_emitter.reset(aabort)
            audio_end_emitter.reset(aend)
            audio_chunk_emitter.reset(achunk)
            audio_start_emitter.reset(astart)
            token_clear_emitter.reset(clear_token)
            token_emitter.reset(tok_token)
            status_emitter.reset(status_token)
            current_user_id.reset(user_token)
            current_session_id.reset(token)

    def _checkpoint_snapshot(
        self,
        session_id: str,
        user_text: str,
        reply: str,
        turn_out: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            turn_index = self._history.next_turn_index(session_id)
        except Exception:  # noqa: BLE001
            turn_index = 0
        keys = (
            "system",
            "user_md",
            "agent_md",
            "ltm",
            "start_turns",
            "compressed",
            "middle_turns",
            "tail_turns",
            "datetime_line",
            "was_compressed",
        )
        snap: dict[str, Any] = {k: turn_out.get(k) for k in keys}
        snap["turn_index"] = turn_index
        snap["reply"] = reply or ""
        snap["user_text"] = user_text
        snap["session_id"] = session_id
        return snap

    @staticmethod
    def _rows_from_turn(
        user_text: str,
        messages: list[Any],
        reply: str,
    ) -> list[HistoryRow]:
        """Project ReAct messages into durable history rows (full tool bodies)."""
        rows: list[HistoryRow] = [HistoryRow(role="user", content=user_text)]
        saw_final_assistant = False
        for m in messages or []:
            if not isinstance(m, BaseMessage):
                continue
            if isinstance(m, HumanMessage):
                # Current-turn user is already the first row; skip duplicates
                # from the LLM message list (context replay + roof).
                continue
            if isinstance(m, ToolMessage):
                content = m.content if isinstance(m.content, str) else str(m.content)
                rows.append(
                    HistoryRow(
                        role="tool",
                        content=content,
                        tool_name=getattr(m, "name", "") or "",
                        tool_call_id=getattr(m, "tool_call_id", "") or "",
                    )
                )
                continue
            if isinstance(m, AIMessage):
                tool_calls = list(m.tool_calls or [])
                content = m.content if isinstance(m.content, str) else str(m.content or "")
                if tool_calls:
                    # Normalize tool_calls to JSON-serializable dicts.
                    serializable = []
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            serializable.append(tc)
                        else:
                            serializable.append(
                                {
                                    "id": getattr(tc, "id", "") or "",
                                    "name": getattr(tc, "name", "") or "",
                                    "args": getattr(tc, "args", {}) or {},
                                    "type": getattr(tc, "type", "tool_call")
                                    or "tool_call",
                                }
                            )
                    rows.append(
                        HistoryRow(
                            role="assistant",
                            content=content or "",
                            tool_calls_json=json.dumps(
                                serializable, ensure_ascii=False
                            ),
                        )
                    )
                else:
                    text = (content or "").strip() or (reply or "")
                    if text:
                        rows.append(HistoryRow(role="assistant", content=text))
                        saw_final_assistant = True
        if not saw_final_assistant and (reply or "").strip():
            rows.append(HistoryRow(role="assistant", content=reply.strip()))
        return rows

    def _enqueue_ltm(
        self,
        session_id: str,
        user_id: str,
        turn_messages: list[dict[str, str]],
        *,
        interrupted: bool,
    ) -> None:
        _ = max(1, int(self._settings.ltm_every_n_turns))
        job = LtmJob(
            user_id=user_id or self._settings.ltm_user_id,
            session_id=session_id,
            messages=list(turn_messages),
        )
        if interrupted:
            logger.info(
                "LTM enqueue after interrupted prior turn session=%s", session_id
            )
        self._ltm_worker.enqueue(job)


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
    interrupted: bool = False,
    speak: bool = True,
    on_status=None,
    on_token=None,
    on_token_clear=None,
    on_audio_start=None,
    on_audio_chunk=None,
    on_audio_end=None,
    on_audio_abort=None,
) -> tuple[str, str]:
    return get_turn_service().handle(
        text,
        session_id,
        user_id=user_id,
        interrupted=interrupted,
        speak=speak,
        on_status=on_status,
        on_token=on_token,
        on_token_clear=on_token_clear,
        on_audio_start=on_audio_start,
        on_audio_chunk=on_audio_chunk,
        on_audio_end=on_audio_end,
        on_audio_abort=on_audio_abort,
    )
