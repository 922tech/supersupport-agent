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

from harness.enums import (  # noqa: E402
    ApprovalMode,
    CheckpointStatus,
    StreamEventType,
)
from harness.turn import TurnResult, get_turn_service, handle_turn  # noqa: E402

app = FastAPI(title="SuperSupport Harness API")


class TurnRequest(BaseModel):
    text: str
    session_id: str | None = None
    user_id: str | None = None
    approval_mode: ApprovalMode | None = None
    locale: str | None = None
    interrupted: bool = False
    speak: bool = True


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


class ToolCallRequest(BaseModel):
    name: str
    arguments: dict | None = None
    session_id: str | None = None
    user_id: str | None = None


class ToolCallResponse(BaseModel):
    name: str
    output: str


@app.on_event("startup")
def on_startup() -> None:
    get_turn_service().ensure_ready()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/turn", response_model=TurnResponse)
def turn(req: TurnRequest):
    result = handle_turn(
        req.text,
        req.session_id,
        user_id=req.user_id,
        approval_mode=req.approval_mode,
        locale=req.locale,
        interrupted=req.interrupted,
        speak=req.speak,
    )
    return TurnResponse(reply=result.reply, session_id=result.session_id)


@app.post("/v1/turn/stream")
def turn_stream(req: TurnRequest):
    """NDJSON: status/token + live TTS audio chunks, then final reply."""

    def gen():
        q: queue.Queue = queue.Queue()

        def on_status(text: str) -> None:
            q.put({"type": StreamEventType.STATUS, "text": text})

        def on_token(text: str) -> None:
            q.put({"type": StreamEventType.TOKEN, "text": text})

        def on_token_clear() -> None:
            q.put({"type": StreamEventType.TOKEN_CLEAR})

        def on_audio_start(sample_rate: int) -> None:
            q.put(
                {
                    "type": StreamEventType.AUDIO_START,
                    "format": "pcm16",
                    "sampleRate": int(sample_rate or 24000),
                }
            )

        def on_audio_chunk(pcm: bytes) -> None:
            q.put(
                {
                    "type": StreamEventType.AUDIO,
                    "data": base64.b64encode(pcm).decode("ascii"),
                }
            )

        def on_audio_end() -> None:
            q.put({"type": StreamEventType.AUDIO_END})

        def on_audio_abort() -> None:
            q.put({"type": StreamEventType.AUDIO_ABORT})

        def worker() -> None:
            try:
                def on_confirmation(pending: dict) -> None:
                    q.put(
                        {
                            "type": StreamEventType.CONFIRMATION_REQUIRED,
                            **(pending or {}),
                        }
                    )

                result = handle_turn(
                    req.text,
                    req.session_id,
                    user_id=req.user_id,
                    approval_mode=req.approval_mode,
                    locale=req.locale,
                    interrupted=req.interrupted,
                    speak=req.speak,
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_audio_start=on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                    on_audio_end=on_audio_end,
                    on_audio_abort=on_audio_abort,
                    on_confirmation=on_confirmation,
                )
                if result.status == CheckpointStatus.AWAITING_CONFIRMATION:
                    q.put(
                        {
                            "type": StreamEventType.PAUSED,
                            "session_id": result.session_id,
                            "confirmation_id": result.confirmation_id,
                            "pending": result.pending,
                        }
                    )
                else:
                    q.put(
                        {
                            "type": StreamEventType.FINAL,
                            "reply": result.reply,
                            "session_id": result.session_id,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                q.put({"type": StreamEventType.ERROR, "message": str(exc)})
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




class TurnResumeRequest(BaseModel):
    session_id: str
    confirmation_id: str
    decision: str  # approve | reject
    reject_reason: str | None = None
    speak: bool = True


@app.post("/v1/turn/resume")
def turn_resume(req: TurnResumeRequest):
    """Approve or reject a paused MCP confirmation; NDJSON like /v1/turn/stream."""

    def gen():
        q: queue.Queue = queue.Queue()

        def on_status(text: str) -> None:
            q.put({"type": StreamEventType.STATUS, "text": text})

        def on_token(text: str) -> None:
            q.put({"type": StreamEventType.TOKEN, "text": text})

        def on_token_clear() -> None:
            q.put({"type": StreamEventType.TOKEN_CLEAR})

        def on_audio_start(sample_rate: int) -> None:
            q.put(
                {
                    "type": StreamEventType.AUDIO_START,
                    "format": "pcm16",
                    "sampleRate": int(sample_rate or 24000),
                }
            )

        def on_audio_chunk(pcm: bytes) -> None:
            q.put(
                {
                    "type": StreamEventType.AUDIO,
                    "data": base64.b64encode(pcm).decode("ascii"),
                }
            )

        def on_audio_end() -> None:
            q.put({"type": StreamEventType.AUDIO_END})

        def on_audio_abort() -> None:
            q.put({"type": StreamEventType.AUDIO_ABORT})

        def worker() -> None:
            try:
                result = get_turn_service().resume(
                    req.session_id,
                    req.confirmation_id,
                    decision=req.decision,
                    reject_reason=req.reject_reason,
                    speak=req.speak,
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_audio_start=on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                    on_audio_end=on_audio_end,
                    on_audio_abort=on_audio_abort,
                )
                if result.status == CheckpointStatus.AWAITING_CONFIRMATION:
                    q.put(
                        {
                            "type": StreamEventType.CONFIRMATION_REQUIRED,
                            **(result.pending or {}),
                        }
                    )
                    q.put(
                        {
                            "type": StreamEventType.PAUSED,
                            "session_id": result.session_id,
                            "confirmation_id": result.confirmation_id,
                            "pending": result.pending,
                        }
                    )
                else:
                    q.put(
                        {
                            "type": StreamEventType.FINAL,
                            "reply": result.reply,
                            "session_id": result.session_id,
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                q.put({"type": StreamEventType.ERROR, "message": str(exc)})
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/v1/tools")
def list_tools():
    from harness.tool_api import list_openai_tools

    return {"tools": list_openai_tools()}


@app.post("/v1/tools/call", response_model=ToolCallResponse)
def call_tool(req: ToolCallRequest):
    from harness.tool_api import invoke_tool

    name = (req.name or "").strip()
    output = invoke_tool(
        name,
        req.arguments or {},
        session_id=req.session_id or "",
        user_id=req.user_id or "",
    )
    return ToolCallResponse(name=name, output=output)

if __name__ == '__main__':
    logging.getLogger('langfuse').setLevel(logging.DEBUG)
    logging.getLogger('mem0').setLevel(logging.DEBUG)
