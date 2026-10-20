"""OpenRouter TTS helpers — stream pcm16 audio for spoken sentences."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator

import httpx

from harness.config import get_settings

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?…])(?:\s+|$)")


def split_speakable(buffer: str) -> tuple[list[str], str]:
    """Pull complete sentences from buffer; return (sentences, remainder)."""
    text = buffer or ""
    out: list[str] = []
    while True:
        m = _SENTENCE_END.search(text)
        if not m:
            break
        piece = text[: m.end()].strip()
        text = text[m.end() :]
        if piece:
            out.append(piece)
    # Also flush a long clause without terminal punct (voice latency).
    if len(text) >= 160 and (" " in text):
        # Break at last space before 160 chars.
        cut = text.rfind(" ", 0, 160)
        if cut > 40:
            out.append(text[:cut].strip())
            text = text[cut + 1 :]
    return out, text


def stream_speech(text: str) -> Iterator[bytes]:
    """Yield pcm16 LE mono chunks from OpenRouter /audio/speech."""
    spoken = (text or "").strip()
    if not spoken:
        return
    s = get_settings()
    model = s.openrouter_tts_model
    voice = s.openrouter_tts_voice
    url = f"{s.openrouter_base_url.rstrip('/')}/audio/speech"
    headers = {
        "Authorization": f"Bearer {s.openrouter_api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5173",
        "X-Title": "SuperSupport",
    }
    body = {
        "model": model,
        "input": spoken,
        "voice": voice,
        "response_format": "pcm",
    }
    logger.info("TTS stream %d chars model=%s voice=%s", len(spoken), model, voice)
    with httpx.Client(proxy=s.http_proxy, timeout=120.0) as client:
        with client.stream("POST", url, headers=headers, json=body) as res:
            if res.status_code >= 400:
                err = res.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"TTS failed: {res.status_code} {err}")
            for chunk in res.iter_bytes():
                if chunk:
                    yield chunk
