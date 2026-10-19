from __future__ import annotations

import logging
import threading
import uuid

from harness.config import get_settings
from harness.graph import SupportAgentGraph
from harness.ltm_worker import LtmJob, LtmUpdateWorker
from harness.repos.history import HistoryRepository, OpenSearchHistoryRepository
from harness.repos.ltm import LongTermMemoryRepository, Mem0LongTermMemoryRepository
from harness.runtime import current_session_id, status_emitter

logger = logging.getLogger(__name__)


class TurnService:
    """API-facing entry for a single user turn (history owned by harness)."""

    def __init__(
        self,
        graph: SupportAgentGraph | None = None,
        history: HistoryRepository | None = None,
        ltm: LongTermMemoryRepository | None = None,
        ltm_worker: LtmUpdateWorker | None = None,
    ) -> None:
        self._history = history or OpenSearchHistoryRepository()
        self._ltm = ltm if ltm is not None else Mem0LongTermMemoryRepository()
        self._graph = graph or SupportAgentGraph(
            history=self._history, ltm=self._ltm
        )
        self._ltm_worker = ltm_worker or LtmUpdateWorker(self._ltm)
        self._settings = get_settings()
        # Inter-session streak of successful uninterrupted turns (process-local).
        self._streak_lock = threading.Lock()
        self._uninterrupted_streak = 0
        self._pending_messages: list[dict[str, str]] = []

    def ensure_ready(self) -> None:
        self._history.ensure_ready()
        self._ltm.ensure_ready()
        self._graph.ensure_ready()
        self._ltm_worker.start()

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
        interrupted: bool = False,
        on_status=None,
    ) -> tuple[str, str]:
        sid = (session_id or "").strip() or str(uuid.uuid4())
        user_text = (text or "").strip()
        if not user_text:
            return "I did not catch that. Could you say it again?", sid

        # Prior answer was interrupted → reset LTM batch streak.
        if interrupted:
            self._reset_ltm_streak("prior turn interrupted")

        token = current_session_id.set(sid)
        status_token = status_emitter.set(on_status)
        try:
            try:
                reply = self._graph.run(sid, user_text)
            except Exception:
                self._reset_ltm_streak("graph failed")
                raise

            self._history.append(sid, "user", user_text)
            if reply:
                self._history.append(sid, "assistant", reply)

            self._note_successful_turn(
                sid,
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": reply or ""},
                ],
            )
            return reply, sid
        finally:
            status_emitter.reset(status_token)
            current_session_id.reset(token)

    def _reset_ltm_streak(self, reason: str) -> None:
        with self._streak_lock:
            if self._uninterrupted_streak or self._pending_messages:
                logger.info(
                    "LTM streak reset (%s) was_streak=%d pending=%d",
                    reason,
                    self._uninterrupted_streak,
                    len(self._pending_messages),
                )
            self._uninterrupted_streak = 0
            self._pending_messages.clear()

    def _note_successful_turn(
        self, session_id: str, turn_messages: list[dict[str, str]]
    ) -> None:
        """Count uninterrupted turns; every N, enqueue mem0 update on worker."""
        every_n = max(1, int(self._settings.ltm_every_n_turns))
        user_id = self._settings.ltm_user_id
        job: LtmJob | None = None
        with self._streak_lock:
            self._pending_messages.extend(turn_messages)
            self._uninterrupted_streak += 1
            streak = self._uninterrupted_streak
            if streak >= every_n:
                job = LtmJob(
                    user_id=user_id,
                    session_id=session_id,
                    messages=list(self._pending_messages),
                )
                self._pending_messages.clear()
                self._uninterrupted_streak = 0
        if job is not None:
            self._ltm_worker.enqueue(job)
        else:
            logger.debug(
                "LTM streak %d/%d (no enqueue yet)", streak, every_n
            )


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
    interrupted: bool = False,
    on_status=None,
) -> tuple[str, str]:
    return get_turn_service().handle(
        text, session_id, interrupted=interrupted, on_status=on_status
    )
