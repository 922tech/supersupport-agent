import base64
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any, Literal

import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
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
from harness.config import (  # noqa: E402
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_TURNS,
    MAX_MESSAGES_LIMIT,
    MAX_TURNS_LIMIT,
)
from harness.turn import TurnResult, get_turn_service, handle_turn  # noqa: E402
from harness.cipher import mcp_headers_from_sealed  # noqa: E402


# API-edge upload cap — not enforced inside harness/turn.
def _env_upload_max_bytes() -> int:
    raw = (os.getenv("FILE_UPLOAD_MAX_BYTES") or "").strip()
    default = 10 * 1024 * 1024
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


FILE_UPLOAD_MAX_BYTES = _env_upload_max_bytes()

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


class McpTools(
    RootModel[dict[str, list[str] | Literal["all"]] | Literal["all"] | None]
):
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
    def __get_pydantic_json_schema__(
        cls, core_schema: Any, handler: Any
    ) -> dict[str, Any]:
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
                    "max_turns": DEFAULT_MAX_TURNS,
                }
            ]
        }
    )

    text: str = Field(description="User utterance for this turn.")
    session_id: str | None = Field(
        default=None, description="Existing session id; created if omitted."
    )
    user_id: str | None = Field(
        default=None, description="End-user id for LTM/history."
    )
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
    max_turns: int = Field(
        default=DEFAULT_MAX_TURNS,
        ge=1,
        le=MAX_TURNS_LIMIT,
        description=(
            "Max agent/tool graph steps for this turn "
            f"(1-{MAX_TURNS_LIMIT}; values above the limit are rejected)."
        ),
    )


class TurnResponse(BaseModel):
    reply: str
    session_id: str
    status: str = Field(
        default=str(CheckpointStatus.COMPLETE),
        description="complete | awaiting_confirmation | …",
    )
    confirmation_id: str = Field(
        default="",
        description="Set when status is awaiting_confirmation.",
    )
    pending: dict[str, Any] | None = Field(
        default=None,
        description="Pending MCP confirmation payload when paused.",
    )
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0
    fill: float = 0.0


class CompressTemplatesIn(BaseModel):
    """
      Optional prompts for history compression. Leave empty to use defaults.
    ┌──────┬────────────────────────────────────────────────┬────────────────────────────────────────────────────┐
    │ Fiel │ Role                                           │ When used                                          │
    │ d    │                                                │                                                    │
    ├──────┼────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
    │ prea │ Extra system text for the summarizer (“who you │ Every compress call                                │
    │ mble │ are / how to write”). Stacked after safety.    │                                                    │
    ├──────┼───────────────────────────────────────────────┼────────────────────────────────────────────────────┤
    │ fres │ User prompt for a new note. Needs {content}    │ Default path now — single-shot with no prior       │
    │ h    │ and {template}.                                │                                                    │
    ├──────┼────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
    │ upda │ User prompt for merging into an old note.      │ Only if something still passes a non-empty prior   │
    │ te   │ Needs {content}, {template}, {bounded_prior}.  │ into summarize (production fold_middle does not)   │
    ├──────┼────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
    │ sect │ The required heading layout plugged in as      │ Every compress call (via fresh or update)          │
    │ ions │ {template}. Needs {summary_budget}.            │                                                    │
    ├──────┼────────────────────────────────────────────────┼────────────────────────────────────────────────────┤
    │ hand │ How the finished note is shown to the main     │ After compress, when F4 is injected into context   │
    │ off  │ agent (not the summarizer). Needs {summary}.   │                                                    │
    └──────┴────────────────────────────────────────────────┴────────────────────────────────────────────────────┘
    """

    preamble: str = Field(
        default="",
        description="Extra system text for the summarizer. Empty = default.",
    )
    fresh: str = Field(
        default="",
        description=(
            "Prompt used when writing a new compressed note. "
            "Needs {content} and {template}. Empty = default."
        ),
    )
    update: str = Field(
        default="",
        description=(
            "Prompt for merging into an old note (usually unused). "
            "Needs {content}, {template}, {bounded_prior}. Empty = default."
        ),
    )
    sections: str = Field(
        default="",
        description=(
            "Headings the summary must follow (via {template}). "
            "Needs {summary_budget}. Empty = default."
        ),
    )
    handoff: str = Field(
        default="",
        description=(
            "How the compressed note is shown to the main agent. "
            "Needs {summary}. Empty = default."
        ),
    )


class CreateSessionRequest(BaseModel):
    """Bootstrap session: F0 system prompt + MCP name→URL map."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "system_prompt": "You are SuperSupport for Acme.",
                    "mcp_servers": {"intro-calls": "https://mcp.example/intro/mcp"},
                    "session_id": "sess_123",
                    "max_messages": DEFAULT_MAX_MESSAGES,
                    "memory_enabled": True,
                    "ltm_enabled": True,
                    "compress_prompt": "",
                    "compress": {
                        "preamble": "",
                        "fresh": "",
                        "update": "",
                        "sections": "",
                        "handoff": "",
                    },
                    "middle_n": 0,
                    "mid_turn_checkpoint_every_n": 3,
                    "mid_turn_checkpoint_min_interval_s": 60.0,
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
    max_messages: int = Field(
        default=DEFAULT_MAX_MESSAGES,
        ge=1,
        le=MAX_MESSAGES_LIMIT,
        description=(
            "Max visible user+assistant messages for this session "
            f"(1-{MAX_MESSAGES_LIMIT}); turns fail once the cap is reached."
        ),
    )
    memory_enabled: bool = Field(
        default=True,
        description=(
            "When false, disables USER.md / AGENT.md injection and the "
            "memory_edit / memory_read tools for this session."
        ),
    )
    ltm_enabled: bool = Field(
        default=True,
        description=(
            "When false, disables LTM fetch into context and post-turn "
            "LTM enqueue for this session. Independent of memory_enabled."
        ),
    )
    compress_prompt: str = Field(
        default="",
        description=(
            "Optional policy splice under the harness compression safety/preamble. "
            "Empty means no policy splice."
        ),
    )
    compress: CompressTemplatesIn = Field(
        default_factory=CompressTemplatesIn,
        description=(
            "Optional summarizer / F4 templates (preamble, fresh, update, sections, "
            "handoff). Empty field uses the harness default from prompts.py."
        ),
    )
    middle_n: int = Field(
        default=0,
        ge=0,
        description=(
            "Middle-window size before history compression. "
            "0 uses the server default Settings.middle_n."
        ),
    )
    mid_turn_checkpoint_every_n: int = Field(
        default=3,
        ge=0,
        description=(
            "Append a running checkpoint every N successful tool rounds "
            "(0 disables N-based mid-turn checkpoints)."
        ),
    )
    mid_turn_checkpoint_min_interval_s: float = Field(
        default=60.0,
        ge=0,
        description=(
            "Also checkpoint when this many seconds elapsed since the last "
            "mid-turn snapshot (0 disables time-based mid-turn checkpoints)."
        ),
    )


class CreateSessionResponse(BaseModel):
    session_id: str
    mcp_servers: McpServers
    max_messages: int = DEFAULT_MAX_MESSAGES
    memory_enabled: bool = True
    ltm_enabled: bool = True
    compress_prompt: str = ""
    compress: CompressTemplatesIn = Field(default_factory=CompressTemplatesIn)
    middle_n: int = 0
    mid_turn_checkpoint_every_n: int = 3
    mid_turn_checkpoint_min_interval_s: float = 60.0


class DeleteSessionResponse(BaseModel):
    session_id: str
    history: int = Field(description="History messages deleted.")
    config: int = Field(description="Session config docs deleted.")
    checkpoints: int = Field(description="Checkpoint docs deleted.")
    files: int = Field(default=0, description="Session file blobs deleted.")


class SessionStateResponse(BaseModel):
    """Recoverable runtime state for a session (HITL pause, etc.).

    Extra agent-state fields can be added here later without a new route.
    """

    session_id: str
    status: str = Field(
        description=(
            "`idle` (no checkpoint yet), `awaiting_confirmation`, "
            "`complete`, `superseded`, or other checkpoint status."
        ),
    )
    confirmation_id: str = Field(
        default="",
        description="Set when status is awaiting_confirmation.",
    )
    pending: dict[str, Any] | None = Field(
        default=None,
        description=("Pending tool confirmation payload when paused; otherwise null."),
    )


class HistoryMessageOut(BaseModel):
    turn_index: int
    role: str
    content: str
    turn_id: str
    created_at: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessageOut]
    total: int
    limit: int
    offset: int


class HistorySearchHit(BaseModel):
    turn_index: int
    role: str
    content: str
    turn_id: str
    created_at: str
    score: float


class HistorySearchResponse(BaseModel):
    session_id: str
    query: str
    hits: list[HistorySearchHit]


class MemoryResponse(BaseModel):
    target: Literal["user", "agent"]
    content: str
    user_id: str | None = None
    session_id: str | None = None


class MemoryUpsertRequest(BaseModel):
    target: Literal["user", "agent"] = Field(
        description="user = USER.md; agent = AGENT.md. Both keyed by user_id (cross-session)."
    )
    content: str = Field(
        description="Full markdown body to store as the latest revision."
    )
    user_id: str | None = Field(
        default=None,
        description="Required for both targets (USER.md and AGENT.md are per-user).",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional last-touch session id (not the memory key).",
    )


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
                    "arguments": {"when": "friday"},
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
    arguments: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional key/value tool args on approve; omit to use pending.arguments."
        ),
    )
    speak: bool = True


@app.on_event("startup")
def on_startup() -> None:
    from harness.config import warn_if_nonstandard_llm_provider

    warn_if_nonstandard_llm_provider()
    get_turn_service().ensure_ready()


def _usage_fields(result: TurnResult | None = None) -> dict[str, Any]:
    if result is not None and (
        result.total_tokens or result.context_used or result.context_budget
    ):
        return {
            "input_tokens": int(result.input_tokens or 0),
            "output_tokens": int(result.output_tokens or 0),
            "total_tokens": int(result.total_tokens or 0),
            "context_used": int(result.context_used or 0),
            "context_budget": int(result.context_budget or 0),
            "fill": float(result.fill or 0.0),
        }
    return {}


def _mcp_headers_or_400(alias: str | None, credentials: str | None) -> dict[str, str]:
    from fastapi import HTTPException

    try:
        return mcp_headers_from_sealed(alias, credentials)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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

    mcp_headers = _mcp_headers_or_400(req.mcp_key_alias, req.mcp_credentials)
    try:
        result = handle_turn(
            req.text,
            req.session_id,
            user_id=req.user_id,
            approval_mode=req.approval_mode,
            locale=req.locale,
            mcp_tools=req.mcp_tools.root,  # type: ignore[arg-type]
            mcp_headers=mcp_headers,
            interrupted=req.interrupted,
            speak=req.speak,
            max_turns=req.max_turns,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TurnResponse(
        reply=result.reply,
        session_id=result.session_id,
        status=str(result.status),
        confirmation_id=result.confirmation_id or "",
        pending=result.pending or None,
        **_usage_fields(result),
    )


@app.post(
    "/v1/turn/stream",
    operation_id="turn_stream",
    summary="Run a text turn (NDJSON stream)",
    tags=["turn"],
)
def turn_stream(req: TurnRequest):
    """NDJSON: status/token + live TTS audio chunks, then final reply."""
    mcp_headers = _mcp_headers_or_400(req.mcp_key_alias, req.mcp_credentials)

    def gen():
        q: queue.Queue = queue.Queue()

        def on_status(text: str) -> None:
            q.put({"type": StreamEventType.STATUS, "text": text})

        def on_token(text: str) -> None:
            q.put({"type": StreamEventType.TOKEN, "text": text})

        def on_token_clear() -> None:
            q.put({"type": StreamEventType.TOKEN_CLEAR})

        def on_usage(payload: dict) -> None:
            q.put({"type": StreamEventType.USAGE, **(payload or {})})

        def on_checkpoint(payload: dict) -> None:
            q.put({"type": StreamEventType.CHECKPOINT, **(payload or {})})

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
                    mcp_headers=mcp_headers,
                    interrupted=req.interrupted,
                    speak=req.speak,
                    max_turns=req.max_turns,
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_usage=on_usage,
                    on_checkpoint=on_checkpoint,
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
                            **_usage_fields(result),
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

    from harness.session import SessionExistsError

    sid = (req.session_id or "").strip() or str(uuid.uuid4())
    try:
        cfg = get_turn_service().session.create_session(
            session_id=sid,
            system_prompt=req.system_prompt,
            mcp_servers=req.mcp_servers.root,
            max_messages=req.max_messages,
            memory_enabled=req.memory_enabled,
            ltm_enabled=req.ltm_enabled,
            compress_prompt=req.compress_prompt,
            compress=req.compress.model_dump(),
            middle_n=req.middle_n,
            mid_turn_checkpoint_every_n=req.mid_turn_checkpoint_every_n,
            mid_turn_checkpoint_min_interval_s=req.mid_turn_checkpoint_min_interval_s,
        )
    except SessionExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CreateSessionResponse(
        session_id=cfg.session_id,
        mcp_servers=McpServers(cfg.mcp_servers),
        max_messages=cfg.max_messages,
        memory_enabled=cfg.memory_enabled,
        ltm_enabled=cfg.ltm_enabled,
        compress_prompt=cfg.compress_prompt,
        compress=CompressTemplatesIn(**cfg.compress.to_dict()),
        middle_n=int(cfg.middle_n or 0),
        mid_turn_checkpoint_every_n=int(cfg.mid_turn_checkpoint_every_n),
        mid_turn_checkpoint_min_interval_s=float(
            cfg.mid_turn_checkpoint_min_interval_s
        ),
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
        max_messages=cfg.max_messages,
        memory_enabled=cfg.memory_enabled,
        ltm_enabled=cfg.ltm_enabled,
        compress_prompt=cfg.compress_prompt,
        compress=CompressTemplatesIn(**cfg.compress.to_dict()),
        middle_n=int(cfg.middle_n or 0),
        mid_turn_checkpoint_every_n=int(cfg.mid_turn_checkpoint_every_n),
        mid_turn_checkpoint_min_interval_s=float(
            cfg.mid_turn_checkpoint_min_interval_s
        ),
    )


class SessionFileOut(BaseModel):
    file_id: str
    name: str
    mime: str
    size: int
    status: str = "active"
    created_at: str = ""


class SessionFileListResponse(BaseModel):
    session_id: str
    files: list[SessionFileOut]


class SessionFileDeleteResponse(BaseModel):
    session_id: str
    file_id: str
    deleted: bool
    soft: bool = True


def _require_session(session_id: str) -> str:
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id required")
    cfg = get_turn_service().session.get_session_config(sid)
    if cfg is None:
        raise HTTPException(status_code=404, detail="session not found")
    return sid


async def _read_upload_capped(upload: UploadFile, *, max_bytes: int) -> bytes:
    """Read multipart bytes with an API-edge size cap."""
    cl = upload.headers.get("content-length") if upload.headers else None
    if cl:
        try:
            if int(cl) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"file too large (max {max_bytes} bytes)",
                )
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    while True:
        piece = await upload.read(64 * 1024)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"file too large (max {max_bytes} bytes)",
            )
        chunks.append(piece)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    return data


@app.post(
    "/v1/sessions/{session_id}/files",
    response_model=SessionFileOut,
    operation_id="upload_session_file",
    summary="Upload a session file (bytes)",
    tags=["sessions"],
)
async def upload_session_file(
    session_id: str,
    file: UploadFile = File(..., description="Raw file bytes"),
):
    """Accept file bytes, store blob, register ledger ``files`` pointer.

    Size limit is API-only (``FILE_UPLOAD_MAX_BYTES``, default 10MiB).
    """
    sid = _require_session(session_id)
    data = await _read_upload_capped(file, max_bytes=FILE_UPLOAD_MAX_BYTES)
    name = (file.filename or "").strip() or "upload.bin"
    mime = (file.content_type or "").strip() or "application/octet-stream"
    try:
        file_id, meta = get_turn_service().session.register_file(
            sid, name=name, mime=mime, data=data
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SessionFileOut(
        file_id=file_id,
        name=meta.name,
        mime=meta.mime,
        size=meta.size,
        status=meta.status,
        created_at=meta.created_at,
    )


@app.get(
    "/v1/sessions/{session_id}/files",
    response_model=SessionFileListResponse,
    operation_id="list_session_files",
    summary="List session files",
    tags=["sessions"],
)
def list_session_files(session_id: str):
    sid = _require_session(session_id)
    files = get_turn_service().session.list_files(sid)
    return SessionFileListResponse(
        session_id=sid,
        files=[SessionFileOut(**f) for f in files],
    )


@app.delete(
    "/v1/sessions/{session_id}/files/{file_id}",
    response_model=SessionFileDeleteResponse,
    operation_id="delete_session_file",
    summary="Soft-delete a session file",
    tags=["sessions"],
)
def delete_session_file(session_id: str, file_id: str):
    sid = _require_session(session_id)
    deleted = get_turn_service().session.delete_file(sid, file_id, soft=True)
    if not deleted:
        raise HTTPException(status_code=404, detail="file not found")
    return SessionFileDeleteResponse(
        session_id=sid, file_id=file_id, deleted=True, soft=True
    )


@app.delete(
    "/v1/sessions/{session_id}",
    response_model=DeleteSessionResponse,
    operation_id="delete_session",
    summary="Delete session history + config (+ checkpoints)",
    tags=["sessions"],
)
def delete_session(session_id: str):
    """Purge session-scoped data from OpenSearch.

    Deletes conversation history, session config revisions, and checkpoints.
    Does not remove USER.md / AGENT.md or mem0 LTM (those are per-user).
    """
    from fastapi import HTTPException

    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id required")
    try:
        counts = get_turn_service().session.delete_session(sid)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DeleteSessionResponse(session_id=sid, **counts)


@app.get(
    "/v1/sessions/{session_id}/state",
    response_model=SessionStateResponse,
    operation_id="get_session_state",
    summary="Get recoverable session runtime state",
    tags=["sessions"],
)
def get_session_state(session_id: str):
    """Return live session state (e.g. pending HITL after refresh)."""
    from fastapi import HTTPException

    state = get_turn_service().session.get_session_state(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="session not found")
    return SessionStateResponse(**state)


@app.get(
    "/v1/sessions/{session_id}/history",
    response_model=HistoryResponse,
    operation_id="session_history",
    summary="List session history",
    tags=["sessions"],
)
def session_history(
    session_id: str,
    limit: int = Query(50, ge=1, le=500, description="Page size."),
    offset: int = Query(0, ge=0, description="Number of messages to skip."),
):
    msgs, total = get_turn_service().session.list_history(
        session_id, limit=limit, offset=offset, visible_only=True
    )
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
        total=total,
        limit=limit,
        offset=offset,
    )


@app.get(
    "/v1/sessions/{session_id}/history/search",
    response_model=HistorySearchResponse,
    operation_id="session_history_search",
    summary="Search session history",
    tags=["sessions"],
)
def session_history_search(
    session_id: str,
    q: str = Query(..., min_length=1, description="Full-text query or ref=<turn_id>."),
    top_k: int = Query(5, ge=1, le=20, description="Max hits to return."),
):
    hits = get_turn_service().session.search_history(
        session_id, q, top_k=top_k, visible_only=True
    )
    return HistorySearchResponse(
        session_id=session_id,
        query=q,
        hits=[
            HistorySearchHit(
                turn_index=m.turn_index,
                role=m.role,
                content=m.content,
                turn_id=m.turn_id,
                created_at=m.created_at,
                score=score,
            )
            for m, score in hits
        ],
    )


@app.get(
    "/v1/memory",
    response_model=MemoryResponse,
    operation_id="get_memory",
    summary="Fetch latest USER/AGENT memory",
    tags=["memory"],
)
def get_memory(
    target: Literal["user", "agent"] = Query(...),
    user_id: str | None = Query(default=None),
    session_id: str | None = Query(default=None),
):
    from fastapi import HTTPException

    if not (user_id or "").strip():
        raise HTTPException(
            status_code=400,
            detail="user_id required when target=user or target=agent",
        )
    try:
        content = get_turn_service().session.get_memory(
            target,
            session_id=session_id or "",
            user_id=user_id or "",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return MemoryResponse(
        target=target,
        content=content,
        user_id=user_id,
        session_id=session_id,
    )


@app.put(
    "/v1/memory",
    response_model=MemoryResponse,
    operation_id="upsert_memory",
    summary="Upsert USER/AGENT memory (append revision)",
    tags=["memory"],
)
def upsert_memory(req: MemoryUpsertRequest):
    from fastapi import HTTPException

    if not (req.user_id or "").strip():
        raise HTTPException(
            status_code=400,
            detail="user_id required when target=user or target=agent",
        )
    try:
        content = get_turn_service().session.upsert_memory(
            req.target,
            req.content,
            session_id=req.session_id or "",
            user_id=req.user_id or "",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return MemoryResponse(
        target=req.target,
        content=content,
        user_id=req.user_id,
        session_id=req.session_id,
    )


@app.post(
    "/v1/turn/resume",
    operation_id="turn_resume",
    summary="Resume a paused confirmation (NDJSON)",
    tags=["turn"],
)
def turn_resume(req: TurnResumeRequest):
    """Approve or reject a paused MCP confirmation; NDJSON like /v1/turn/stream."""
    from fastapi import HTTPException

    mcp_headers = _mcp_headers_or_400(req.mcp_key_alias, req.mcp_credentials)

    # Empty {} is treated as "no override" (same as omit) — skip schema check.
    if (req.decision or "").strip().lower() == "approve" and req.arguments:
        try:
            get_turn_service().validate_resume_arguments(
                req.session_id,
                req.confirmation_id,
                req.arguments,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def gen():
        q: queue.Queue = queue.Queue()

        def on_status(text: str) -> None:
            q.put({"type": StreamEventType.STATUS, "text": text})

        def on_token(text: str) -> None:
            q.put({"type": StreamEventType.TOKEN, "text": text})

        def on_token_clear() -> None:
            q.put({"type": StreamEventType.TOKEN_CLEAR})

        def on_usage(payload: dict) -> None:
            q.put({"type": StreamEventType.USAGE, **(payload or {})})

        def on_checkpoint(payload: dict) -> None:
            q.put({"type": StreamEventType.CHECKPOINT, **(payload or {})})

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
                    mcp_headers=mcp_headers,
                    arguments=req.arguments,
                    speak=req.speak,
                    on_status=on_status,
                    on_token=on_token,
                    on_token_clear=on_token_clear,
                    on_usage=on_usage,
                    on_checkpoint=on_checkpoint,
                    on_audio_start=on_audio_start,
                    on_audio_chunk=on_audio_chunk,
                    on_audio_end=on_audio_end,
                    on_audio_abort=on_audio_abort,
                )
                if getattr(result, "timed_out", False):
                    q.put(
                        {
                            "type": StreamEventType.TOOL_TIMED_OUT,
                            "session_id": result.session_id,
                            "confirmation_id": result.confirmation_id
                            or req.confirmation_id,
                            "message": result.timeout_message
                            or (
                                "This action timed out and may or may not "
                                "have completed. Please verify before retrying."
                            ),
                        }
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
                            **_usage_fields(result),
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
    from harness.tools import list_openai_tools

    return {"tools": list_openai_tools()}


@app.post(
    "/v1/tools/call",
    response_model=ToolCallResponse,
    operation_id="call_tool",
    summary="Invoke a harness tool",
    tags=["tools"],
)
def call_tool(req: ToolCallRequest):
    from harness.tools import invoke_tool

    name = (req.name or "").strip()
    output = invoke_tool(
        name,
        req.arguments or {},
        session_id=req.session_id or "",
        user_id=req.user_id or "",
    )
    return ToolCallResponse(name=name, output=output)


if __name__ == "__main__":
    logging.getLogger("langfuse").setLevel(logging.DEBUG)
    logging.getLogger("mem0").setLevel(logging.DEBUG)
