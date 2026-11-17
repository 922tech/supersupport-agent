"""Background queue + worker for append-only checkpoint snapshots."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Any

from harness.repos.checkpoint import CheckpointRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckpointJob:
    session_id: str
    snapshot: dict[str, Any] = field(default_factory=dict)


class CheckpointPersistWorker:
    """Daemon thread that appends checkpoint docs without blocking the turn path."""

    def __init__(self, checkpoint: CheckpointRepository) -> None:
        self._checkpoint = checkpoint
        self._q: queue.Queue[CheckpointJob | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop,
            name="checkpoint-persist-worker",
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
            logger.info("Checkpoint persist worker started")

    def enqueue(self, job: CheckpointJob) -> None:
        self.start()
        self._q.put(job)
        logger.info(
            "Checkpoint job enqueued session=%s turn_index=%s qsize=%d",
            job.session_id,
            job.snapshot.get("turn_index"),
            self._q.qsize(),
        )

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            try:
                if job is None:
                    return
                cid = self._checkpoint.append(job.session_id, job.snapshot, refresh=True)
                logger.info(
                    "Checkpoint job done session=%s id=%s",
                    job.session_id,
                    cid,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Checkpoint worker failed: %s", exc)
            finally:
                self._q.task_done()
