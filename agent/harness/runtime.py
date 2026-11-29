from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar

# Legacy identity ContextVars — prefer harness.turn_scope.TurnScope / active_*.
# Still mirrored by bind_turn_scope for older call sites.
current_session_id: ContextVar[str] = ContextVar("current_session_id", default="")

current_user_id: ContextVar[str] = ContextVar("current_user_id", default="")

# When False, LiveTtsBridge stays silent (text-chat turns).
tts_enabled: ContextVar[bool] = ContextVar("tts_enabled", default=True)

# Optional per-turn status callback (short user-facing wait lines)
StatusEmitter = Callable[[str], None]
status_emitter: ContextVar[StatusEmitter | None] = ContextVar(
    "status_emitter", default=None
)

# Optional per-turn token callback (LLM text deltas)
TokenEmitter = Callable[[str], None]
token_emitter: ContextVar[TokenEmitter | None] = ContextVar(
    "token_emitter", default=None
)

# Optional usage callback (API input/output tokens + context fill)
UsageEmitter = Callable[[dict], None]
usage_emitter: ContextVar[UsageEmitter | None] = ContextVar(
    "usage_emitter", default=None
)

# Optional mid-turn checkpoint callback (running snapshots)
CheckpointEmitter = Callable[[dict], None]
checkpoint_emitter: ContextVar[CheckpointEmitter | None] = ContextVar(
    "checkpoint_emitter", default=None
)

# Clear streamed draft (e.g. before tool-call status replaces a partial reply)
ClearEmitter = Callable[[], None]
token_clear_emitter: ContextVar[ClearEmitter | None] = ContextVar(
    "token_clear_emitter", default=None
)

# Live TTS PCM (harness → Nest → browser)
AudioStartEmitter = Callable[[int], None]
AudioChunkEmitter = Callable[[bytes], None]
AudioEndEmitter = Callable[[], None]
AudioAbortEmitter = Callable[[], None]
audio_start_emitter: ContextVar[AudioStartEmitter | None] = ContextVar(
    "audio_start_emitter", default=None
)
audio_chunk_emitter: ContextVar[AudioChunkEmitter | None] = ContextVar(
    "audio_chunk_emitter", default=None
)
audio_end_emitter: ContextVar[AudioEndEmitter | None] = ContextVar(
    "audio_end_emitter", default=None
)
audio_abort_emitter: ContextVar[AudioAbortEmitter | None] = ContextVar(
    "audio_abort_emitter", default=None
)


def emit_status(text: str) -> None:
    """Push a short interactive wait line to the current turn's UI (if any)."""
    msg = (text or "").strip()
    if not msg:
        return
    # Keep voice-UI friendly: one short sentence.
    if len(msg) > 120:
        msg = msg[:117].rstrip() + "…"
    fn = status_emitter.get()
    if fn is not None:
        try:
            fn(msg)
        except Exception:  # noqa: BLE001
            pass


def emit_token(text: str) -> None:
    """Push an LLM text delta to the current turn's UI (if any)."""
    if not text:
        return
    fn = token_emitter.get()
    if fn is not None:
        try:
            fn(text)
        except Exception:  # noqa: BLE001
            pass


def emit_token_clear() -> None:
    """Ask the UI to drop the in-progress streamed draft."""
    fn = token_clear_emitter.get()
    if fn is not None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass


def emit_usage(payload: dict) -> None:
    """Push cumulative usage / context fill for the current turn."""
    if not payload:
        return
    fn = usage_emitter.get()
    if fn is not None:
        try:
            fn(dict(payload))
        except Exception:  # noqa: BLE001
            pass


def emit_checkpoint(payload: dict) -> None:
    """Push a mid-turn running checkpoint event to the host."""
    if not payload:
        return
    fn = checkpoint_emitter.get()
    if fn is not None:
        try:
            fn(dict(payload))
        except Exception:  # noqa: BLE001
            pass


def emit_audio_start(*, sample_rate: int = 24000) -> None:
    fn = audio_start_emitter.get()
    if fn is not None:
        try:
            fn(sample_rate)
        except Exception:  # noqa: BLE001
            pass


def emit_audio(pcm: bytes) -> None:
    if not pcm:
        return
    fn = audio_chunk_emitter.get()
    if fn is not None:
        try:
            fn(pcm)
        except Exception:  # noqa: BLE001
            pass


def emit_audio_end() -> None:
    fn = audio_end_emitter.get()
    if fn is not None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass


def emit_audio_abort() -> None:
    fn = audio_abort_emitter.get()
    if fn is not None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            pass
