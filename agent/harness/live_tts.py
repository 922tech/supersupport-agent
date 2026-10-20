"""Overlap LLM token streaming with sentence-level TTS → emit_audio PCM."""

from __future__ import annotations

import contextvars
import logging
import queue
import threading

from harness.runtime import emit_audio, emit_audio_abort, emit_audio_end, emit_audio_start
from harness.tts import split_speakable, stream_speech

logger = logging.getLogger(__name__)


class LiveTtsBridge:
    """Feed token deltas; speak complete sentences as they form (ordered)."""

    def __init__(self) -> None:
        self._buf = ""
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._started = False
        self._abort = threading.Event()
        self._lock = threading.Lock()
        self._emitted_audio = False
        # Capture ContextVars for the TTS worker thread.
        self._ctx = contextvars.copy_context()

    @property
    def emitted_audio(self) -> bool:
        return self._emitted_audio

    def feed(self, delta: str) -> None:
        if self._abort.is_set() or not delta:
            return
        self._buf += delta
        sentences, self._buf = split_speakable(self._buf)
        for s in sentences:
            self._enqueue(s)

    def flush(self) -> None:
        """End of successful answer — speak remainder and wait for TTS drain."""
        if self._abort.is_set():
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
        self._abort.set()
        self._buf = ""
        # Unblock worker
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

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None or self._abort.is_set():
                    return
                if not self._started:
                    emit_audio_start(sample_rate=24000)
                    self._started = True
                    self._emitted_audio = True
                for pcm in stream_speech(item):
                    if self._abort.is_set():
                        return
                    emit_audio(pcm)
            except Exception:  # noqa: BLE001
                logger.exception("live TTS sentence failed")
            finally:
                self._q.task_done()
