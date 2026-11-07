import base64
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any, Literal

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.responses import StreamingResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    field_validator,
    model_validator,
)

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

API_TITLE = "SuperSupport Harness API"
API_VERSION = "1.0.0"
API_DESCRIPTION = """HTTP harness for text turns, HITL resume, session bootstrap, and tools.

**MCP**
- `POST /v1/sessions` — register `mcp_servers` `{name: http(s) URL}` + F0 `system_prompt`
- Each turn / resume — sealed `mcp_credentials` (X25519) by `mcp_key_alias`; never stored
- `mcp_tools` — per-turn allowlist (`"all"` | `{server: "all"|[tools]}`)
"""

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


def _openapi_sort(value: Any) -> Any:
    """Recursively sort object keys so /openapi.json is byte-stable."""
    if isinstance(value, dict):
        return {k: _openapi_sort(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_openapi_sort(v) for v in value]
    return value


def custom_openapi() -> dict[str, Any]:
    if app.openapi_schema is not None:
        return app.openapi_schema
    schema = get_openapi(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        routes=app.routes,
    )
    schema["openapi"] = "3.1.0"
    app.openapi_schema = _openapi_sort(schema)
    return app.openapi_schema


app.openapi = custom_openapi  # type: ignore[method-assign]


class McpServers(RootModel[dict[str, str]]):
    """Session MCP registry: `{name: http(s) URL}`.

    Credentials are **not** here — send sealed `mcp_credentials` per turn/resume.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"intro-calls": "https://mcp.example/intro/mcp"},
                {},
            ]
        }
    )

    root: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, v: object) -> dict[str, str]:
        from collections.abc import Mapping

        from harness.session import normalize_mcp_servers

        if v is None:
            return {}
        if isinstance(v, McpServers):
            return dict(v.root)
        if isinstance(v, RootModel):
            v = v.root
        if not isinstance(v, Mapping):
            raise ValueError("mcp_servers must be an object of {name: url}")
        return normalize_mcp_servers(v)


class McpTools(RootModel[dict[str, list[str] | Literal["all"]] | Literal["all"] | None]):
    """Per-turn MCP allowlist.

    Accepted shapes:
    - omit / `null` / `"all"` → unrestricted
    - `{}` → no MCP tools this turn
    - `{"server": "all"}` → every tool on that server
    - `{"server": ["tool_a", "tool_b"]}` → those tools only
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                "all",
                {"intro-calls": "all"},
                {"intro-calls": ["book_slot", "list_slots"]},
                {},
            ]
        }
    )

    root: dict[str, list[str] | Literal["all"]] | Literal["all"] | None = None

    @model_validator(mode="before")
    @classmethod
    def _validate(cls, v: object) -> object:
        from harness.turn_scope import normalize_mcp_tools

        # default_factory / omitted field may pass PydanticUndefined
        if v is None or type(v).__name__ == "PydanticUndefinedType":
            normalize_mcp_tools(None)
            return None
        normalize_mcp_tools(v)  # type: ignore[arg-type]
        return v

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: Any) -> dict[str, Any]:
        return {
            "title": "McpTools",
            "description": (
                "Per-turn MCP allowlist. "
                '`"all"` / null = unrestricted; `{}` = none; '
                '`{"server":"all"}` or `{"server":["tool",...]}`.'
            ),
            "anyOf": [
                {"type": "string", "const": "all"},
                {
                    "type": "object",
                    "additionalProperties": {
                        "anyOf": [
                            {"type": "string", "const": "all"},
                            {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "uniqueItems": True,
                            },
                        ]
                    },
                },
                {"type": "null"},
            ],
            "examples": [
                "all",
                {"intro-calls": "all"},
                {"intro-calls": ["book_slot", "list_slots"]},
                {},
            ],
        }


class TurnRequest(BaseModel):
    """Run one text turn (non-stream or stream body)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "text": "Book an intro call tomorrow at 2pm",
                    "session_id": "sess_123",
                    "user_id": "user_456",
                    "approval_mode": "confirm",
                    "mcp_tools": {"intro-calls": ["book_slot"]},
                    "mcp_key_alias": "voice-1",
                    "mcp_credentials": "<base64-sealed-headers-json>",
                    "speak": True,
                }
            ]
        }
    )

    text: str = Field(description="User utterance for this turn.")
    session_id: str | None = Field(
        default=None, description="Existing session id; created if omitted."
    )
    user_id: str | None = Field(default=None, description="End-user id for LTM/history.")
    approval_mode: ApprovalMode | None = Field(
        default=None,
        description="`confirm` (HITL) or `auto`. Defaults from server settings.",
    )
    locale: str | None = Field(default=None, description="BCP-47 locale hint.")
    mcp_tools: McpTools = Field(
        default_factory=McpTools,
        description="Per-turn MCP allowlist. Core harness tools always available.",
    )
    mcp_key_alias: str | None = Field(
        default=None,
        description="Keyring alias for X25519 sealed-box private key (PEM).",
    )
    mcp_credentials: str | None = Field(
        default=None,
        description="Base64 X25519 sealed-box ciphertext of MCP headers JSON.",
    )
    interrupted: bool = Field(
        default=False, description="Prior turn was barge-in interrupted."
    )
    speak: bool = Field(default=True, description="Enable TTS audio on stream.")


class TurnResponse(BaseModel):
    reply: str
    session_id: str


class CreateSessionRequest(BaseModel):
    """Bootstrap session: F0 system prompt + MCP name→URL map."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "system_prompt": "You are SuperSupport for Acme.",
                    "mcp_servers": {
                        "intro-calls": "https://mcp.example/intro/mcp"
                    },
                    "session_id": "sess_123",
                }
            ]
        }
    )

    system_prompt: str = Field(description="F0 system prompt for this session.")
    mcp_servers: McpServers = Field(
        default_factory=McpServers,
        description="MCP registry `{name: http(s) URL}`. Creds are per turn.",
    )
    session_id: str | None = Field(
        default=None, description="Optional stable id; UUID if omitted."
    )


class CreateSessionResponse(BaseModel):
    session_id: str
    mcp_servers: McpServers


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
    name: str = Field(description="Harness tool name.")
    arguments: dict[str, Any] | None = Field(
        default=None, description="JSON arguments for the tool."
    )
    session_id: str | None = None
    user_id: str | None = None


class ToolCallResponse(BaseModel):
    name: str
    output: str


class TurnResumeRequest(BaseModel):
    """Approve/reject a paused turn.

    `mcp_tools` / `mcp_servers` come from checkpoint / session — not this body.
    Re-send sealed `mcp_credentials` when the paused turn had MCP auth.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "sess_123",
                    "confirmation_id": "cnf_abc",
                    "decision": "approve",
                    "mcp_key_alias": "voice-1",
                    "mcp_credentials": "<base64-sealed-headers-json>",
                }
            ]
        }
    )

    session_id: str
    confirmation_id: str
    decision: Literal["approve", "reject"] = Field(
        description="HITL decision for the pending MCP tool call."
    )
    reject_reason: str | None = Field(
        default=None, description="Optional reason when decision is reject."
    )
    mcp_key_alias: str | None = Field(
        default=None, description="Keyring alias; required with mcp_credentials."
    )
    mcp_credentials: str | None = Field(
        default=None,
        description="Re-send sealed headers JSON each resume (never stored).",
    )
    speak: bool = True

@app.on_event("startup")
def on_startup() -> None:
    from harness.config import warn_if_nonstandard_llm_provider

    warn_if_nonstandard_llm_provider()
    get_turn_service().ensure_ready()


@app.get("/health", operation_id="health", summary="Liveness", tags=["meta"])
def health():
    return {"ok": True}


@app.post(
    "/v1/turn",
    response_model=TurnResponse,
    operation_id="turn",
    summary="Run a text turn",
    tags=["turn"],
)
def turn(req: TurnRequest):
    from fastapi import HTTPException

    try:
        result = handle_turn(
            req.text,
            req.session_id,
            user_id=req.user_id,
            approval_mode=req.approval_mode,
            locale=req.locale,
            mcp_tools=req.mcp_tools.root,  # type: ignore[arg-type]
            mcp_key_alias=req.mcp_key_alias,
            mcp_credentials=req.mcp_credentials,
            interrupted=req.interrupted,
            speak=req.speak,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TurnResponse(reply=result.reply, session_id=result.session_id)



@app.post(
    "/v1/turn/stream",
    operation_id="turn_stream",
    summary="Run a text turn (NDJSON stream)",
    tags=["turn"],
)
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
                    mcp_tools=req.mcp_tools.root,  # type: ignore[arg-type]
                    mcp_key_alias=req.mcp_key_alias,
                    mcp_credentials=req.mcp_credentials,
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


@app.post(
    "/v1/sessions",
    response_model=CreateSessionResponse,
    operation_id="create_session",
    summary="Create session (prompt + MCP servers)",
    tags=["sessions"],
)
def create_session(req: CreateSessionRequest):
    import uuid

    from fastapi import HTTPException

    sid = (req.session_id or "").strip() or str(uuid.uuid4())
    try:
        cfg = get_turn_service().session.create_session(
            session_id=sid,
            system_prompt=req.system_prompt,
            mcp_servers=req.mcp_servers.root,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CreateSessionResponse(
        session_id=cfg.session_id,
        mcp_servers=McpServers(cfg.mcp_servers),
    )


@app.get(
    "/v1/sessions/{session_id}",
    response_model=CreateSessionResponse,
    operation_id="get_session",
    summary="Get session config",
    tags=["sessions"],
)
def get_session(session_id: str):
    from fastapi import HTTPException

    cfg = get_turn_service().session.get_session_config(session_id)
    if cfg is None:
        raise HTTPException(status_code=404, detail="session not found")
    return CreateSessionResponse(
        session_id=cfg.session_id,
        mcp_servers=McpServers(cfg.mcp_servers),
    )


@app.get(
    "/v1/sessions/{session_id}/history",
    response_model=HistoryResponse,
    operation_id="session_history",
    summary="List session history",
    tags=["sessions"],
)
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


@app.post(
    "/v1/turn/resume",
    operation_id="turn_resume",
    summary="Resume a paused confirmation (NDJSON)",
    tags=["turn"],
)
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
                    mcp_key_alias=req.mcp_key_alias,
                    mcp_credentials=req.mcp_credentials,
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


@app.get(
    "/v1/tools",
    operation_id="list_tools",
    summary="List OpenAI-style tool schemas",
    tags=["tools"],
)
def list_tools():
    from harness.tool_api import list_openai_tools

    return {"tools": list_openai_tools()}


@app.post(
    "/v1/tools/call",
    response_model=ToolCallResponse,
    operation_id="call_tool",
    summary="Invoke a harness tool",
    tags=["tools"],
)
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
