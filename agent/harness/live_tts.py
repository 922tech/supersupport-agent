"""Sentence-level TTS with prefetch: next sentence synthesizes while current plays.

feed() enqueues speakable sentences as the LLM streams. A small pool runs
OpenRouter /audio/speech ahead of the playhead; PCM is still emitted in order.
"""

from __future__ import annotations

import contextvars
import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from harness.runtime import emit_audio, emit_audio_abort, emit_audio_end, emit_audio_start
from harness.tts import split_speakable, stream_speech

logger = logging.getLogger(__name__)

# How many TTS HTTP requests to keep in flight ahead of the playhead.
_PREFETCH = 2


@dataclass
class _TtsJob:
    text: str
    chunks: queue.Queue[bytes | None] = field(default_factory=queue.Queue)
    error: BaseException | None = None

    def run(self, abort: threading.Event) -> None:
        try:
            for pcm in stream_speech(self.text):
                if abort.is_set():
                    break
                self.chunks.put(pcm)
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
            logger.exception("live TTS sentence failed")
        finally:
            self.chunks.put(None)


class LiveTtsBridge:
    """Feed token deltas; prefetch TTS for upcoming sentences; emit PCM in order."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self._buf = ""
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._started = False
        self._abort = threading.Event()
        self._lock = threading.Lock()
        self._emitted_audio = False
        self._ctx = contextvars.copy_context()
        self._pool: ThreadPoolExecutor | None = None

    @property
    def emitted_audio(self) -> bool:
        return self._emitted_audio

    def feed(self, delta: str) -> None:
        if not self._enabled or self._abort.is_set() or not delta:
            return
        self._buf += delta
        sentences, self._buf = split_speakable(self._buf)
        for s in sentences:
            self._enqueue(s)

    def flush(self) -> None:
        """End of successful answer — speak remainder and wait for TTS drain."""
        if not self._enabled or self._abort.is_set():
            return
        rem = self._buf.strip()
        self._buf = ""
        if rem:
            self._enqueue(rem)
        self._enqueue(None)
        self._join_worker()
        if self._emitted_audio and not self._abort.is_set():
            emit_audio_end()

    def cancel(self) -> None:
        """Tool-call / discard path — stop speaking and tell the client."""
        if not self._enabled:
            return
        self._abort.set()
        self._buf = ""
        try:
            self._q.put_nowait(None)
        except Exception:  # noqa: BLE001
            pass
        self._join_worker()
        if self._emitted_audio:
            emit_audio_abort()
            self._emitted_audio = False

    def _enqueue(self, item: str | None) -> None:
        self._q.put(item)
        self._ensure_worker()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._pool = ThreadPoolExecutor(
                max_workers=_PREFETCH, thread_name_prefix="tts-fetch"
            )
            self._thread = threading.Thread(
                target=self._ctx.run,
                args=(self._loop,),
                name="live-tts",
                daemon=True,
            )
            self._thread.start()

    def _join_worker(self) -> None:
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=120)
        self._thread = None
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    def _loop(self) -> None:
        pool = self._pool
        if pool is None:
            return

        # Jobs submitted for TTS, waiting to be played in order.
        pipeline: list[_TtsJob] = []
        sentences_done = False

        def fill() -> None:
            nonlocal sentences_done
            while (
                not sentences_done
                and len(pipeline) < _PREFETCH
                and not self._abort.is_set()
            ):
                # Non-blocking if we already have something to play; else wait.
                timeout = 0.0 if pipeline else None
                try:
                    item = self._q.get(timeout=timeout) if timeout is not None else self._q.get()
                except queue.Empty:
                    return
                try:
                    if item is None or self._abort.is_set():
                        sentences_done = True
                        return
                    job = _TtsJob(item)
                    pool.submit(job.run, self._abort)
                    pipeline.append(job)
                finally:
                    self._q.task_done()

        try:
            while not self._abort.is_set():
                fill()
                if not pipeline:
                    if sentences_done:
                        return
                    continue

                job = pipeline.pop(0)
                # Kick next fetch ASAP while we drain this job's PCM.
                fill()

                if not self._started:
                    emit_audio_start(sample_rate=24000)
                    self._started = True
                    self._emitted_audio = True

                while not self._abort.is_set():
                    chunk = job.chunks.get()
                    if chunk is None:
                        break
                    emit_audio(chunk)
                if job.error is not None and not self._abort.is_set():
                    logger.error("TTS job error: %s", job.error)
        finally:
            # Drain any leftover sentence markers so flush() can join cleanly.
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                self._q.task_done()
                if item is None:
                    sentences_done = True
