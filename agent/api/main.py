import base64
import json
import logging
import queue
import threading
from pathlib import Path

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
os.environ.setdefault("MEM0_TELEMETRY", "false")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logging.getLogger("harness").setLevel(logging.INFO)

from harness.turn import get_turn_service, handle_turn  # noqa: E402

app = FastAPI(title="SuperSupport Harness API")


class TurnRequest(BaseModel):
    text: str
    session_id: str | None = None
    user_id: str | None = None
    interrupted: bool = False


class TurnResponse(BaseModel):
    reply: str
    session_id: str


class HistoryMessageOut(BaseModel):
    turn_index: int
    role: str
    content: str
    turn_id: str
    created_at: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessageOut]


@app.on_event("startup")
def on_startup() -> None:
    get_turn_service().ensure_ready()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/turn", response_model=TurnResponse)
def turn(req: TurnRequest):
    reply, session_id = handle_turn(
        req.text,
        req.session_id,
        user_id=req.user_id,
        interrupted=req.interrupted,
    )
    return TurnResponse(reply=reply, session_id=session_id)


@app.post("/v1/turn/stream")
def turn_stream(req: TurnRequest):
    """NDJSON: status/token + live TTS audio chunks, then final reply."""

    def gen():
        q: queue.Queue = queue.Queue()

        def on_status(text: str) -> None:
            q.put({"type": "status", "text": text})

        def on_token(text: str) -> None:
            q.put({"type": "token", "text": text})

        def on_token_clear() -> None:
            q.put({"type": "token_clear"})

        def on_audio_start(sample_rate: int) -> None:
            q.put(
                {
                    "type": "audio.start",
                    "format": "pcm16",
                    "sampleRate": int(sample_rate or 24000),
                }
            )

        def on_audio_chunk(pcm: bytes) -> None:
            q.put(
                {
                    "type": "audio",
                    "data": base64.b64encode(pcm).decode("ascii"),
                }
            )

        def on_audio_end() -> None:
            q.put({"type": "audio.end"})

        def on_audio_abort() -> None:
            q.put({"type": "audio.abort"})

        def worker() -> None:
            try:
                reply, sid = handle_turn(
                    req.text,
                    req.session_id,
                    user_id=req.user_id,
                    interrupted=req.interrupted,
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_audio_start=on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                    on_audio_end=on_audio_end,
                    on_audio_abort=on_audio_abort,
                )
                q.put({"type": "final", "reply": reply, "session_id": sid})
            except Exception as exc:  # noqa: BLE001
                q.put({"type": "error", "message": str(exc)})
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/v1/sessions/{session_id}/history", response_model=HistoryResponse)
def session_history(session_id: str):
    msgs = get_turn_service().list_history(session_id)
    return HistoryResponse(
        session_id=session_id,
        messages=[
            HistoryMessageOut(
                turn_index=m.turn_index,
                role=m.role,
                content=m.content,
                turn_id=m.turn_id,
                created_at=m.created_at,
            )
            for m in msgs
        ],
    )
if __name__ == '__main__':
    logging.getLogger('langfuse').setLevel(logging.DEBUG)
    logging.getLogger('mem0').setLevel(logging.DEBUG)
