"""Background queue + worker thread for mem0 long-term memory updates."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any

from harness.repos.ltm import LongTermMemoryRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LtmJob:
    user_id: str
    session_id: str
    messages: list[dict[str, str]]


class LtmUpdateWorker:
    """Daemon thread that pulls LtmJob items and calls ltm.remember."""

    def __init__(self, ltm: LongTermMemoryRepository) -> None:
        self._ltm = ltm
        self._q: queue.Queue[LtmJob | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop,
            name="ltm-update-worker",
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
            logger.info("LTM update worker started")

    def enqueue(self, job: LtmJob) -> None:
        self.start()
        self._q.put(job)
        logger.info(
            "LTM job enqueued user=%s session=%s msgs=%d qsize=%d",
            job.user_id,
            job.session_id,
            len(job.messages),
            self._q.qsize(),
        )

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is None:
                    return
                self._ltm.remember(job.session_id, list(job.messages), user_id=job.user_id)
                logger.info(
                    "LTM job done user=%s session=%s msgs=%d",
                    job.user_id,
                    job.session_id,
                    len(job.messages),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("LTM worker failed: %s", exc)
            finally:
                self._q.task_done()
