"""Background queue + worker for OpenSearch history persistence."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from harness.repos.history import HistoryRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoryRow:
    role: str
    content: str
    tool_name: str = ""
    tool_call_id: str = ""
    tool_calls_json: str = ""


@dataclass(frozen=True)
class HistoryJob:
    session_id: str
    rows: list[HistoryRow] = field(default_factory=list)
    user_id: str = ""


class HistoryPersistWorker:
    """Daemon thread that appends history rows without blocking the turn path."""

    def __init__(self, history: HistoryRepository) -> None:
        self._history = history
        self._q: queue.Queue[HistoryJob | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop,
            name="history-persist-worker",
            daemon=True,
        )
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._thread.start()
            logger.info("History persist worker started")

    def enqueue(self, job: HistoryJob) -> None:
        self.start()
        self._q.put(job)
        logger.info(
            "History job enqueued session=%s rows=%d qsize=%d",
            job.session_id,
            len(job.rows),
            self._q.qsize(),
        )

    def persist_sync(self, job: HistoryJob, *, refresh: bool = False) -> list[Any]:
        """Append history rows on the caller thread; return saved messages.

        Used at response finish so the final frame can include ``turn_id``.
        When ``refresh=True`` (sync finish path), the last row is indexed with
        refresh so immediate history list/search sees the new turn_id.
        Checkpoint / LTM remain async elsewhere.
        """
        from harness.repos.history import HistoryMessage

        if not job.rows:
            return []
        # Allocate contiguous turn_index once, then append without re-querying.
        base = self._history.next_turn_index(job.session_id)
        saved: list[HistoryMessage] = []
        last = len(job.rows) - 1
        for i, row in enumerate(job.rows):
            msg = self._history.append(
                job.session_id,
                row.role,
                row.content,
                refresh=bool(refresh and i == last),
                tool_name=row.tool_name,
                tool_call_id=row.tool_call_id,
                tool_calls_json=row.tool_calls_json,
                turn_index=base + i,
                user_id=job.user_id,
            )
            saved.append(msg)
        logger.info(
            "History sync done session=%s rows=%d",
            job.session_id,
            len(job.rows),
        )
        return saved

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is None:
                    return
                self.persist_sync(job)
            except Exception as exc:  # noqa: BLE001
                logger.warning("History worker failed: %s", exc)
            finally:
                self._q.task_done()
