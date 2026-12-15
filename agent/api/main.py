import base64
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any, Literal

import os

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.openapi.utils import get_openapi
from fastapi.responses import StreamingResponse
from pydantic import (
    AliasChoices,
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
logger = logging.getLogger("api")

from harness.enums import (  # noqa: E402
    ApprovalMode,
    CheckpointStatus,
    StreamEventType,
)
from harness.config import (  # noqa: E402
    DEFAULT_MAX_MESSAGES,
    DEFAULT_MAX_LLM_CALLS,
    MAX_MESSAGES_LIMIT,
    MAX_LLM_CALLS_LIMIT,
)
from harness.turn import TurnResult, get_turn_service, handle_turn  # noqa: E402
from harness.cipher import mcp_headers_from_sealed  # noqa: E402
from harness.attachments import TurnAttachment
from harness.idempotency import (
    IdempotencyConflictError,
    TurnInProgressError,
    normalize_idempotency_key,
)
from harness.llm import TurnLlmConfig  # noqa: E402
from harness.turn_cancel import request_turn_stop  # noqa: E402



API_TITLE = "SuperSupport Harness API"
API_VERSION = "1.0.0"
API_DESCRIPTION = """HTTP harness for text turns, HITL resume, session bootstrap, and tools.

**Session bootstrap (`POST /v1/sessions`)**
- `system_prompt` — F0 system prompt for the whole session
- `mcp_servers` — `{name: http(s) URL}` registry (credentials are per-turn, never here)
- `bound_mcp_tools` — `{server: [tools]}` MCP tools bound as native LLM tools (`tools=` / F2)
- Cap / memory: `max_messages`, `memory_enabled`, `ltm_enabled`, `max_llm_calls`
- History compression: `compress_prompt` + `compress` (`preamble` / `fresh` / `update` / `sections` / `handoff`)
- Mid-turn checkpoints: `mid_turn_checkpoint_every_n`, `mid_turn_checkpoint_min_interval_s`
- External reasoning: `bridges` (`pre_turn` / `post_draft`) + default `hooks_enabled`

**MCP (per turn / resume)**
- Auth: sealed `mcp_credentials` (X25519 + `mcp_key_alias`) and/or plain `mcp_headers`; never stored
- Allowlist: `mcp_tools` (`"all"` | `{server: "all"|[tools]}`)

**Attachments (per turn)**
- `attachments[]` — OpenAI-style chat attachments on the turn (`type`, `name`, `mime`, optional `url` / `key` / `id` / `size`)
- Ephemeral: harness keeps stub + URL only in history/context; **never** stores or fetches binary
- Not session-scoped; harness never persists file bytes

**Idempotency**
- Session: client-chosen `session_id` — retry with same id returns existing config
- Turn: optional `Idempotency-Key` header; same key replays the first result (claims in resume-claim index)

**LLM (per turn)**
- Optional `llm` override: OpenAI-compatible `model`, `base_url`, `secret`, plus
  optional `timeout` / `temperature` / `top_p` / `max_tokens` / penalties / `extra_body` / `enable_thinking`
- Secret is ephemeral (not written to session, history, or checkpoint)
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


class BoundMcpTools(RootModel[dict[str, list[str]] | None]):
    """Per-turn MCP tools to bind as native LLM tools (F2 / tools=).

    Accepted shapes:
    - omit / `null` / `{}` → none bound (meta-tools only)
    - `{"server": ["tool_a", "tool_b"]}` → those tools appear beside core tools
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"ecommerce": ["run_kql"]},
                {"intro-calls": ["book_slot", "list_slots"]},
                {},
            ]
        }
    )

    root: dict[str, list[str]] | None = None

    @model_validator(mode="before")
    @classmethod
    def _validate(cls, v: object) -> object:
        from harness.turn_scope import normalize_bound_mcp_tools

        if v is None or type(v).__name__ == "PydanticUndefinedType":
            normalize_bound_mcp_tools(None)
            return None
        normalize_bound_mcp_tools(v)  # type: ignore[arg-type]
        return v

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: Any, handler: Any
    ) -> dict[str, Any]:
        return {
            "title": "BoundMcpTools",
            "description": (
                "Per-turn MCP tools bound into the LLM tools= channel. "
                "Omit/null/{} = none; "
                '`{"server":["tool",...]}` only (no "all").'
            ),
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                },
                {"type": "null"},
            ],
            "examples": [
                {"ecommerce": ["run_kql"]},
                {"intro-calls": ["book_slot", "list_slots"]},
                {},
            ],
        }



class BridgeContextIn(BaseModel):
    """Which recent history the external canvas receives for this binding."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "n_last_turns": 6,
                    "include": ["user", "assistant", "tool"],
                },
                {
                    "n_last_turns": 3,
                    "include": ["user", "assistant"],
                },
            ]
        }
    )

    n_last_turns: int = Field(
        default=6,
        ge=0,
        le=32,
        description=(
            "How many most-recent completed turns to pack into the bridge "
            "context (0 = none). Packed from the in-memory structured turns "
            "already loaded for this turn — no extra DB fetch."
        ),
        examples=[6, 3, 0],
    )
    include: list[str] = Field(
        default_factory=lambda: ["user", "assistant", "tool"],
        description=(
            "Message roles to include when packing bridge context. "
            "Typical values: `user`, `assistant`, `tool`, `system`. "
            "Unknown roles are ignored."
        ),
        examples=[["user", "assistant", "tool"], ["user", "assistant"]],
    )


class BridgeBindingIn(BaseModel):
    """One external-reasoning binding (`pre_turn` or `post_draft`).

    Inactive when `enabled` is false or `canvas_id` is empty — agent behavior
    is unchanged.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "enabled": True,
                    "canvas_id": "canvas_precheck_v1",
                    "execution": "jit",
                    "max_feedback_calls": 1,
                    "on_reject": "abort_turn",
                    "context": {
                        "n_last_turns": 4,
                        "include": ["user", "assistant"],
                    },
                },
                {
                    "enabled": False,
                    "canvas_id": "",
                    "execution": "jit",
                    "max_feedback_calls": 1,
                    "on_reject": "continue",
                    "context": {
                        "n_last_turns": 6,
                        "include": ["user", "assistant", "tool"],
                    },
                },
            ]
        }
    )

    enabled: bool = Field(
        default=False,
        description=(
            "Master switch for this binding. Must be true **and** `canvas_id` "
            "non-empty for the external call to run."
        ),
        examples=[True, False],
    )
    canvas_id: str = Field(
        default="",
        description=(
            "Target agent-canvas / workflow id on the bridge service. "
            "Empty string keeps the binding inactive even if `enabled` is true."
        ),
        examples=["canvas_precheck_v1", "wf_revise_draft"],
    )
    execution: Literal["jit", "workflow_run"] = Field(
        default="jit",
        description=(
            "`jit` = foreground SSE (`POST /agents/chat/completions`) and wait "
            "inline; `workflow_run` = background Conductor "
            "(`POST .../workflow-runs`) then poll/wait for completion."
        ),
        examples=["jit", "workflow_run"],
    )
    max_feedback_calls: int = Field(
        default=1,
        ge=1,
        le=16,
        description=(
            "Max bridge feedback calls (reject→revise) allowed for this binding "
            "in one turn."
        ),
        examples=[1, 2],
        validation_alias=AliasChoices("max_feedback_calls", "max_rounds"),
    )
    on_reject: Literal["continue", "abort_turn"] = Field(
        default="continue",
        description=(
            "Only meaningful for `pre_turn`. When the canvas rejects: "
            "`continue` lets the ReAct loop proceed; `abort_turn` skips the "
            "graph, stops in-flight bridges, and returns a localized abort notice."
        ),
        examples=["continue", "abort_turn"],
    )
    context: BridgeContextIn = Field(
        default_factory=BridgeContextIn,
        description="History packer knobs for messages sent to the canvas.",
    )


class BridgesConfigIn(BaseModel):
    """External reasoning bindings for a session (or per-turn overlay).

    Omitted / all bindings disabled → agent runs exactly as before (no external
    canvas calls). Session defaults apply; a turn may overlay the same shape.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "pre_turn": {
                        "enabled": True,
                        "canvas_id": "canvas_precheck_v1",
                        "execution": "jit",
                        "max_feedback_calls": 1,
                        "on_reject": "abort_turn",
                        "context": {
                            "n_last_turns": 4,
                            "include": ["user", "assistant"],
                        },
                    },
                    "post_draft": {
                        "enabled": True,
                        "canvas_id": "canvas_revise_v2",
                        "execution": "workflow_run",
                        "max_feedback_calls": 2,
                        "on_reject": "continue",
                        "context": {
                            "n_last_turns": 6,
                            "include": ["user", "assistant", "tool"],
                        },
                    },
                },
                {
                    "pre_turn": {"enabled": False, "canvas_id": ""},
                    "post_draft": {"enabled": False, "canvas_id": ""},
                },
            ]
        }
    )

    pre_turn: BridgeBindingIn = Field(
        default_factory=BridgeBindingIn,
        description=(
            "Runs once after scope/context floors are ready and **before** the "
            "ReAct graph. Use for policy gates / intake. Honors `on_reject`. "
            "Skipped when `hooks_enabled` is false for the turn."
        ),
    )
    post_draft: BridgeBindingIn = Field(
        default_factory=BridgeBindingIn,
        description=(
            "Runs after the agent produces a draft reply (revise / enrich). "
            "`on_reject` is ignored here. Disable per turn with "
            "`bridges.post_draft.enabled: false`."
        ),
    )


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
                    "max_llm_calls": DEFAULT_MAX_LLM_CALLS,
                },
                {
                    "text": "Summarize open tickets",
                    "session_id": "sess_123",
                    "mcp_headers": {"Authorization": "Bearer sk-mcp-ephemeral"},
                    "mcp_tools": "all",
                    "hooks_enabled": True,
                    "bridges": {
                        "pre_turn": {
                            "enabled": True,
                            "canvas_id": "canvas_precheck_v1",
                            "execution": "jit",
                            "on_reject": "abort_turn",
                        },
                        "post_draft": {"enabled": False},
                    },
                    "llm": {
                        "model": "openai/gpt-4o",
                        "base_url": "https://openrouter.ai/api/v1",
                        "secret": "sk-or-ephemeral",
                        "temperature": 0.2,
                        "timeout": 60.0,
                    },
                },
                {
                    "text": "What is wrong with this screenshot?",
                    "session_id": "sess_123",
                    "attachments": [
                        {
                            "type": "image",
                            "name": "screenshot.png",
                            "mime": "image/png",
                            "url": "https://cdn.example/shots/abc.png",
                            "key": "uploads/sess_123/shots/abc.png",
                        }
                    ],
                },
            ]
        }
    )

    text: str = Field(description="User utterance for this turn.")
    system_prompt: str | None = Field(
        default=None,
        description=(
            "Optional caller persona / product system prompt for this turn. "
            "Emitted as the second SystemMessage after the harness guardrails "
            "(from HARNESS_SYSTEM_PROMPT / built-in default). "
            "Omit → session system_prompt when set."
        ),
        examples=["You are SuperSupport for Acme. Be concise."],
    )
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
    mcp_headers: dict[str, str] | None = Field(
        default=None,
        description=(
            "Plain MCP HTTP headers for this turn (e.g. Authorization). "
            "Never stored. May be combined with sealed mcp_credentials; "
            "plain values override on key collision."
        ),
    )
    interrupted: bool = Field(
        default=False, description="Prior turn was barge-in interrupted."
    )
    speak: bool = Field(default=True, description="Enable TTS audio on stream.")
    max_llm_calls: int | None = Field(
        default=None,
        ge=1,
        le=MAX_LLM_CALLS_LIMIT,
        description=(
            "Max LLM calls for this turn (ReAct). Internally recursion_limit = 2×. "
            "Omit/null → session default, else server DEFAULT_MAX_LLM_CALLS. "
            f"Allowed 1-{MAX_LLM_CALLS_LIMIT} when set."
        ),
    )
    hooks_enabled: bool | None = Field(
        default=None,
        description=(
            "When false, skip before/after turn hooks and pre_turn bridge for "
            "this turn. Omit/null → session default (usually true)."
        ),
    )
    bridges: BridgesConfigIn | None = Field(
        default=None,
        description=(
            "Optional per-turn overlay for external reasoning bindings. "
            "Omitted → session/profile only; inactive → no external call. "
            "Set post_draft.enabled false to switch off external revise this turn."
        ),
    )
    attachments: list[TurnAttachment] | None = Field(
        default=None,
        description=(
            "Optional per-turn chat attachments (OpenAI-style). Ephemeral: the "
            "harness records a text stub plus `url` when provided — it does **not** "
            "download or store file bytes. Not scoped to the session ledger."
        ),
        examples=[
            [
                {
                    "type": "image",
                    "name": "screenshot.png",
                    "mime": "image/png",
                    "url": "https://cdn.example/shots/abc.png",
                    "key": "uploads/sess_123/shots/abc.png",
                }
            ]
        ],
    )
    llm: TurnLlmConfig | None = Field(
        default=None,
        description=(
            "Optional OpenAI-compatible model override for this turn only. "
            "Requires model, base_url, and secret. Secret is never persisted."
        ),
    )


class TurnResponse(BaseModel):
    """Non-stream turn result (same finish metadata as NDJSON `final`)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "reply": "Your booking is confirmed for Friday at 3pm.",
                    "session_id": "sess_123",
                    "status": "complete",
                    "confirmation_id": "",
                    "pending": None,
                    "turn_id": "6f2c1a8e-3b9d-4e1f-9a20-112233445566",
                    "input_tokens": 1840,
                    "output_tokens": 96,
                    "total_tokens": 1936,
                    "context_used": 4450,
                    "context_budget": 8900,
                    "fill": 0.5,
                    "cost": 0.0042,
                    "cost_breakdown": [],
                }
            ]
        }
    )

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
    turn_id: str = Field(
        default="",
        description="History id of the assistant message persisted at response finish.",
    )
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    context_used: int = 0
    context_budget: int = 0
    fill: float = 0.0
    cost: float = Field(
        default=0.0,
        description="Sum of LLM gateway `cost` values observed for this turn (when provided).",
    )
    cost_breakdown: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Optional provider-specific per-call usage blobs when the gateway "
            "sent cost metadata. Shape varies by provider; treat as opaque."
        ),
    )


class CompressTemplatesIn(BaseModel):
    """Optional prompts for history compression (session-scoped).

    Leave any field empty (`""`) to keep the harness default from `prompts.py`.

    | Field | Role | Placeholders | When used |
    | --- | --- | --- | --- |
    | `preamble` | Extra system text for the summarizer (“who you are / how to write”), stacked after safety | — | Every compress call |
    | `fresh` | User prompt for a **new** note (default production path) | `{content}`, `{template}` | Single-shot with no prior |
    | `update` | User prompt for merging into an old note | `{content}`, `{template}`, `{bounded_prior}` | Only when a non-empty prior is passed (fold_middle usually does not) |
    | `sections` | Required heading layout plugged in as `{template}` | `{summary_budget}` | Every compress call |
    | `handoff` | How the finished note is shown to the **main** agent (F4), not the summarizer | `{summary}` | After compress, when F4 is injected |
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "preamble": "",
                    "fresh": "",
                    "update": "",
                    "sections": "",
                    "handoff": "",
                },
                {
                    "preamble": "Write terse ops notes for a support agent.",
                    "fresh": (
                        "Compress the following transcript into the section "
                        "template.\n\nTranscript:\n{content}\n\n"
                        "Template:\n{template}"
                    ),
                    "update": (
                        "Update the prior note with new turns.\n\n"
                        "Prior:\n{bounded_prior}\n\nNew:\n{content}\n\n"
                        "Template:\n{template}"
                    ),
                    "sections": (
                        "## Goal\n## Decisions\n## Open questions\n"
                        "## Budget hint (~{summary_budget} tokens)"
                    ),
                    "handoff": (
                        "Earlier conversation (compressed):\n{summary}"
                    ),
                },
            ]
        }
    )

    preamble: str = Field(
        default="",
        description=(
            "Extra system text for the summarizer, stacked after the harness "
            "safety/preamble. Empty = harness default."
        ),
        examples=["", "Write terse ops notes for a support agent."],
    )
    fresh: str = Field(
        default="",
        description=(
            "User prompt when writing a **new** compressed note. "
            "Must include `{content}` and `{template}` if customized. "
            "Empty = harness default."
        ),
        examples=[
            "",
            (
                "Compress the following transcript into the section template.\n\n"
                "Transcript:\n{content}\n\nTemplate:\n{template}"
            ),
        ],
    )
    update: str = Field(
        default="",
        description=(
            "User prompt when merging into an existing note. "
            "Must include `{content}`, `{template}`, `{bounded_prior}` if "
            "customized. Usually unused in production fold_middle. "
            "Empty = harness default."
        ),
        examples=[""],
    )
    sections: str = Field(
        default="",
        description=(
            "Heading layout injected as `{template}` into fresh/update. "
            "Must include `{summary_budget}` if customized. Empty = harness default."
        ),
        examples=[
            "",
            "## Goal\n## Decisions\n## Open questions\n## Budget (~{summary_budget})",
        ],
    )
    handoff: str = Field(
        default="",
        description=(
            "Wrapper that presents the finished note to the main agent (F4). "
            "Must include `{summary}` if customized. Empty = harness default."
        ),
        examples=["", "Earlier conversation (compressed):\n{summary}"],
    )


class CreateSessionRequest(BaseModel):
    """Bootstrap a session: F0 system prompt, MCP registry, and durable config.

    Credentials (`mcp_credentials` / `mcp_headers` / `llm.secret`) are **never**
    accepted here — pass them only on turn / resume.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "system_prompt": "You are SuperSupport for Acme.",
                    "mcp_servers": {
                        "intro-calls": "https://mcp.example/intro/mcp"
                    },
                    "session_id": "sess_123",
                    "max_messages": 200,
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
                    "context_window_budget": 0,
                    "mid_turn_checkpoint_every_n": 3,
                    "mid_turn_checkpoint_min_interval_s": 60.0,
                    "bridges": {
                        "pre_turn": {"enabled": False, "canvas_id": ""},
                        "post_draft": {"enabled": False, "canvas_id": ""},
                    },
                    "hooks_enabled": True,
                    "max_llm_calls": 0,
                },
                {
                    "system_prompt": (
                        "You are SuperSupport. Prefer tools for bookings."
                    ),
                    "mcp_servers": {
                        "intro-calls": "https://mcp.example/intro/mcp",
                        "crm": "https://mcp.example/crm/mcp",
                    },
                    "max_messages": 120,
                    "memory_enabled": True,
                    "ltm_enabled": False,
                    "compress_prompt": (
                        "Prefer retention of booking ids and customer locale."
                    ),
                    "compress": {
                        "preamble": "Write terse ops notes for a support agent.",
                        "fresh": (
                            "Compress the transcript into the template.\n\n"
                            "Transcript:\n{content}\n\nTemplate:\n{template}"
                        ),
                        "update": "",
                        "sections": (
                            "## Goal\n## Decisions\n## Open questions\n"
                            "## Budget (~{summary_budget})"
                        ),
                        "handoff": "Earlier conversation (compressed):\n{summary}",
                    },
                    "middle_n": 24,
                    "context_window_budget": 1500,
                    "mid_turn_checkpoint_every_n": 2,
                    "mid_turn_checkpoint_min_interval_s": 30.0,
                    "bridges": {
                        "pre_turn": {
                            "enabled": True,
                            "canvas_id": "canvas_precheck_v1",
                            "execution": "jit",
                            "max_feedback_calls": 1,
                            "on_reject": "abort_turn",
                            "context": {
                                "n_last_turns": 4,
                                "include": ["user", "assistant"],
                            },
                        },
                        "post_draft": {
                            "enabled": True,
                            "canvas_id": "canvas_revise_v2",
                            "execution": "workflow_run",
                            "max_feedback_calls": 2,
                            "on_reject": "continue",
                            "context": {
                                "n_last_turns": 6,
                                "include": ["user", "assistant", "tool"],
                            },
                        },
                    },
                    "hooks_enabled": True,
                    "max_llm_calls": 12,
                },
            ]
        }
    )

    system_prompt: str = Field(
        description=(
            "F0 system prompt persisted for this session and injected at the "
            "start of every turn's context."
        ),
        examples=["You are SuperSupport for Acme."],
    )
    mcp_servers: McpServers = Field(
        default_factory=McpServers,
        description=(
            "MCP registry `{name: http(s) URL}` for this session. "
            "Auth headers are **not** stored here — send sealed "
            "`mcp_credentials` and/or plain `mcp_headers` on each turn/resume."
        ),
    )
    bound_mcp_tools: BoundMcpTools = Field(
        default_factory=BoundMcpTools,
        description=(
            "MCP tools to expose as native LLM tools on every turn "
            "(`tools=` / F2). Shape `{server: [tool,...]}`. Schemas are "
            "fetched from the MCP server at turn start. HITL still applies; "
            "bound names are allowed even if omitted from per-turn "
            "`mcp_tools`. Meta-tools remain for the long tail."
        ),
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Optional stable session id. If omitted, the server allocates a UUID. "
            "Re-POSTing an existing id returns the existing config unless "
            "overwrite=true (upsert)."
        ),
        examples=["sess_123"],
    )
    overwrite: bool = Field(
        default=False,
        description=(
            "When true, append a new session-config revision for an existing "
            "session_id (upsert). When false, existing sessions are left unchanged."
        ),
    )
    max_messages: int = Field(
        default=DEFAULT_MAX_MESSAGES,
        ge=1,
        le=MAX_MESSAGES_LIMIT,
        description=(
            "Hard cap on visible user+assistant messages retained for this "
            f"session (1–{MAX_MESSAGES_LIMIT}). Further turns fail once the "
            "cap is reached."
        ),
        examples=[200, 120],
    )
    memory_enabled: bool = Field(
        default=True,
        description=(
            "When false: disables USER.md / AGENT.md injection and the "
            "`memory_edit` / `memory_read` tools for this session."
        ),
        examples=[True, False],
    )
    ltm_enabled: bool = Field(
        default=True,
        description=(
            "When false: disables long-term memory fetch into context and "
            "post-turn LTM enqueue. Independent of `memory_enabled`."
        ),
        examples=[True, False],
    )
    compress_prompt: str = Field(
        default="",
        description=(
            "Optional policy splice inserted under the harness compression "
            "safety/preamble (session-wide). Empty = no policy splice. "
            "Distinct from `compress.*` template overrides."
        ),
        examples=["", "Prefer retention of booking ids and customer locale."],
    )
    compress: CompressTemplatesIn = Field(
        default_factory=CompressTemplatesIn,
        description=(
            "Optional summarizer / F4 templates: `preamble`, `fresh`, `update`, "
            "`sections`, `handoff`. Any empty field keeps the harness default "
            "from `prompts.py`."
        ),
    )
    middle_n: int = Field(
        default=0,
        ge=0,
        description=(
            "Deprecated. Ignored for folding; kept for client/OpenSearch "
            "compatibility. Prefer `context_window_budget`."
        ),
        examples=[0, 24],
    )
    context_window_budget: int = Field(
        default=0,
        ge=0,
        description=(
            "Token budget for live middle turn-groups (newest-first packing). "
            "Overflowing older middle groups are folded into F4. "
            "`0` uses the server default `Settings.context_window_budget`."
        ),
        examples=[0, 1500],
    )
    mid_turn_checkpoint_every_n: int = Field(
        default=3,
        ge=0,
        description=(
            "Persist a running mid-turn checkpoint every N successful tool "
            "rounds so HITL/barge-in can resume without orphaned tool calls. "
            "`0` disables N-based mid-turn checkpoints."
        ),
        examples=[3, 2, 0],
    )
    mid_turn_checkpoint_min_interval_s: float = Field(
        default=60.0,
        ge=0,
        description=(
            "Also checkpoint when at least this many seconds have elapsed "
            "since the last mid-turn snapshot. `0` disables time-based "
            "mid-turn checkpoints."
        ),
        examples=[60.0, 30.0, 0.0],
    )
    bridges: BridgesConfigIn = Field(
        default_factory=BridgesConfigIn,
        description=(
            "Session defaults for external reasoning (agent-canvas) bindings: "
            "`pre_turn` and `post_draft`. Default is disabled — omitting or "
            "leaving bindings inactive keeps the agent identical to pre-bridge "
            "behavior. Turns may overlay the same shape via `TurnRequest.bridges`."
        ),
    )
    hooks_enabled: bool = Field(
        default=True,
        description=(
            "Session default for turn hooks. When false, before/after hooks and "
            "the `pre_turn` bridge are skipped unless a turn explicitly sets "
            "`hooks_enabled: true`."
        ),
        examples=[True, False],
    )
    max_llm_calls: int = Field(
        default=0,
        ge=0,
        le=MAX_LLM_CALLS_LIMIT,
        description=(
            "Default max LLM calls per turn for this session. "
            f"`0` = server `DEFAULT_MAX_LLM_CALLS`. Per-turn `max_llm_calls` "
            f"(1–{MAX_LLM_CALLS_LIMIT}) overrides when set."
        ),
        examples=[0, 12],
    )


class CreateSessionResponse(BaseModel):
    """Echo of the durable session config after create/upsert."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "session_id": "sess_123",
                    "mcp_servers": {
                        "intro-calls": "https://mcp.example/intro/mcp"
                    },
                    "max_messages": 200,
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
                    "context_window_budget": 0,
                    "mid_turn_checkpoint_every_n": 3,
                    "mid_turn_checkpoint_min_interval_s": 60.0,
                    "bridges": {
                        "pre_turn": {"enabled": False, "canvas_id": ""},
                        "post_draft": {"enabled": False, "canvas_id": ""},
                    },
                    "hooks_enabled": True,
                    "max_llm_calls": 0,
                }
            ]
        }
    )

    session_id: str = Field(
        description="Allocated or echoed session id.",
        examples=["sess_123"],
    )
    mcp_servers: McpServers = Field(
        description="Persisted MCP registry `{name: http(s) URL}`.",
    )
    bound_mcp_tools: BoundMcpTools = Field(
        default_factory=BoundMcpTools,
        description="Persisted MCP tools bound as native LLM tools.",
    )
    max_messages: int = Field(
        default=DEFAULT_MAX_MESSAGES,
        description="Persisted visible user+assistant message cap.",
    )
    memory_enabled: bool = Field(
        default=True,
        description="Whether USER.md / AGENT.md + memory tools are enabled.",
    )
    ltm_enabled: bool = Field(
        default=True,
        description="Whether LTM fetch/enqueue is enabled for this session.",
    )
    compress_prompt: str = Field(
        default="",
        description="Persisted compression policy splice (may be empty).",
    )
    compress: CompressTemplatesIn = Field(
        default_factory=CompressTemplatesIn,
        description="Persisted summarizer / F4 template overrides.",
    )
    middle_n: int = Field(
        default=0,
        description="Deprecated persisted field; ignored for folding.",
    )
    context_window_budget: int = Field(
        default=0,
        description=(
            "Persisted middle token budget (`0` = server default at runtime)."
        ),
    )
    mid_turn_checkpoint_every_n: int = Field(
        default=3,
        description="Persisted N-based mid-turn checkpoint cadence.",
    )
    mid_turn_checkpoint_min_interval_s: float = Field(
        default=60.0,
        description="Persisted time-based mid-turn checkpoint interval (seconds).",
    )
    bridges: BridgesConfigIn = Field(
        default_factory=BridgesConfigIn,
        description="Persisted external reasoning bindings for this session.",
    )
    hooks_enabled: bool = Field(
        default=True,
        description="Persisted default for turn hooks / pre_turn bridge gating.",
    )
    max_llm_calls: int = Field(
        default=0,
        description="Persisted default max LLM calls per turn (`0` = server default).",
    )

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
    Re-send sealed `mcp_credentials` and/or plain `mcp_headers` when the paused turn had MCP auth.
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
    mcp_headers: dict[str, str] | None = Field(
        default=None,
        description=(
            "Plain MCP HTTP headers for this resume (never stored). "
            "Combined with sealed credentials when both are sent."
        ),
    )
    llm: TurnLlmConfig | None = Field(
        default=None,
        description=(
            "Optional OpenAI-compatible model override for the resumed turn. "
            "Secret is never persisted."
        ),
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
    if result is None:
        return {}
    out: dict[str, Any] = {}
    if result.turn_id:
        out["turn_id"] = str(result.turn_id)
    if result.total_tokens or result.context_used or result.context_budget:
        out.update(
            {
                "input_tokens": int(result.input_tokens or 0),
                "output_tokens": int(result.output_tokens or 0),
                "total_tokens": int(result.total_tokens or 0),
                "context_used": int(result.context_used or 0),
                "context_budget": int(result.context_budget or 0),
                "fill": float(result.fill or 0.0),
            }
        )
    breakdown = [
        x for x in (result.cost_breakdown or []) if isinstance(x, dict)
    ]
    try:
        cost_val = float(result.cost or 0.0)
        if cost_val != cost_val:  # NaN
            cost_val = 0.0
    except (TypeError, ValueError):
        cost_val = 0.0
    if cost_val or breakdown:
        out["cost"] = cost_val
        out["cost_breakdown"] = breakdown
    return out


def _mcp_headers_or_400(
    alias: str | None,
    credentials: str | None,
    plain: dict[str, str] | None = None,
) -> dict[str, str]:
    """Resolve MCP headers from sealed credentials and/or plain map."""
    from fastapi import HTTPException

    try:
        headers = dict(mcp_headers_from_sealed(alias, credentials))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if plain:
        for key, value in dict(plain).items():
            hk = str(key).strip()
            if not hk or value is None:
                continue
            headers[hk] = str(value)
    return headers


@app.get("/health", operation_id="health", summary="Liveness", tags=["meta"])
def health():
    return {"ok": True}




def _request_body_for_log(model: BaseModel) -> dict[str, Any]:
    """Public request fields for debug logs; strip secrets/credentials."""
    data = model.model_dump(mode="json")
    for key in ("mcp_credentials", "mcp_headers", "mcp_key_alias"):
        if key in data and data[key] is not None:
            data[key] = "<redacted>"
    llm = data.get("llm")
    if isinstance(llm, dict) and llm.get("secret") is not None:
        llm = dict(llm)
        llm["secret"] = "<redacted>"
        data["llm"] = llm
    return data


def _log_request_body(route: str, model: BaseModel) -> None:
    try:
        logger.info(
            "request %s body=%s",
            route,
            json.dumps(_request_body_for_log(model), ensure_ascii=False),
        )
    except Exception:  # noqa: BLE001
        logger.exception("failed to log request body for %s", route)


def _resolve_idempotency_key(header_key: str | None) -> str | None:
    """Normalize `Idempotency-Key` header (body field is not accepted)."""
    try:
        return normalize_idempotency_key(header_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _http_idempotency_error(exc: Exception) -> HTTPException:
    if isinstance(exc, TurnInProgressError):
        return HTTPException(
            status_code=409,
            detail={
                "code": "turn_in_progress",
                "message": "turn with this idempotency_key is still running",
                "session_id": exc.session_id,
                "idempotency_key": exc.key,
            },
        )
    if isinstance(exc, IdempotencyConflictError):
        return HTTPException(
            status_code=409,
            detail={
                "code": "idempotency_conflict",
                "message": "idempotency_key reused with a different request body",
                "session_id": exc.session_id,
                "idempotency_key": exc.key,
            },
        )
    return HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/v1/turn",
    response_model=TurnResponse,
    operation_id="turn",
    summary="Run a text turn",
    tags=["turn"],
)
def turn(
    req: TurnRequest,
    idempotency_key_header: str | None = Header(
        default=None, alias="Idempotency-Key"
    ),
):
    from fastapi import HTTPException

    _log_request_body("POST /v1/turn", req)
    mcp_headers = _mcp_headers_or_400(
        req.mcp_key_alias, req.mcp_credentials, req.mcp_headers
    )
    idem_key = _resolve_idempotency_key(idempotency_key_header)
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
            max_llm_calls=req.max_llm_calls,
            bridges=(req.bridges.model_dump() if req.bridges is not None else None),
            hooks_enabled=req.hooks_enabled,
            llm=req.llm,
            system_prompt=req.system_prompt,
            attachments=req.attachments,
            idempotency_key=idem_key,
        )
    except (TurnInProgressError, IdempotencyConflictError) as exc:
        raise _http_idempotency_error(exc) from exc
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
def turn_stream(
    req: TurnRequest,
    idempotency_key_header: str | None = Header(
        default=None, alias="Idempotency-Key"
    ),
):
    """NDJSON stream of turn events (`application/x-ndjson`), one JSON object per line.

    Sample events (illustrative; fields may be omitted when zero/absent):

    ```json
    {"type":"status","text":"Looking up availability…"}
    {"type":"token_clear"}
    {"type":"token","text":"Your booking "}
    {"type":"token","text":"is confirmed."}
    {"type":"usage","input_tokens":1840,"output_tokens":96,"total_tokens":1936,"context_used":4450,"context_budget":8900,"fill":0.5,"cost":0.0042}
    {"type":"audio.start","format":"pcm16","sampleRate":24000}
    {"type":"audio","data":"<base64-pcm16>"}
    {"type":"audio.end"}
    {"type":"checkpoint","checkpoint_id":"ckpt_01","session_id":"sess_123","status":"running","tool_rounds":3}
    {"type":"confirmation_required","confirmation_id":"cnf_abc","server":"intro-calls","tool_name":"book_slot","arguments":{"when":"friday"}}
    {"type":"paused","session_id":"sess_123","confirmation_id":"cnf_abc","pending":{"confirmation_id":"cnf_abc","tool_name":"book_slot"}}
    {"type":"final","reply":"Your booking is confirmed for Friday at 3pm.","session_id":"sess_123","turn_id":"6f2c1a8e-3b9d-4e1f-9a20-112233445566","input_tokens":1840,"output_tokens":96,"total_tokens":1936,"context_used":4450,"context_budget":8900,"fill":0.5,"cost":0.0042}
    {"type":"error","message":"session history full"}
    {"type":"cancelled","session_id":"sess_123","reply":"","input_tokens":100,"output_tokens":20,"total_tokens":120,"context_used":2000,"context_budget":8900,"fill":0.22,"cost":0.0}
    ```

    Notes:
    - `usage` events are cumulative during the turn; `final` repeats finish metadata.
    - `turn_id` is the assistant history id, available only on `final` after sync persist.
    - `cost` is best-effort from the LLM gateway when present. `cost_breakdown` is
      provider-specific and omitted from these samples.
    - Audio events appear only when `speak=true`.
    - HITL pause uses `confirmation_required` then `paused` (no `final` until resume).
- `cancelled` is emitted when `POST /v1/sessions/{session_id}/turn/stop` stops an in-flight turn.
    """
    _log_request_body("POST /v1/turn/stream", req)
    mcp_headers = _mcp_headers_or_400(
        req.mcp_key_alias, req.mcp_credentials, req.mcp_headers
    )
    idem_key = _resolve_idempotency_key(idempotency_key_header)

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
                    max_llm_calls=req.max_llm_calls,
                    bridges=(req.bridges.model_dump() if req.bridges is not None else None),
                    hooks_enabled=req.hooks_enabled,
                    llm=req.llm,
                    system_prompt=req.system_prompt,
                    attachments=req.attachments,
                    idempotency_key=idem_key,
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
                elif result.status == CheckpointStatus.CANCELLED:
                    q.put(
                        {
                            "type": StreamEventType.CANCELLED,
                            "session_id": result.session_id,
                            "reply": result.reply or "",
                            **_usage_fields(result),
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
            except (TurnInProgressError, IdempotencyConflictError) as exc:
                detail = _http_idempotency_error(exc).detail
                q.put(
                    {
                        "type": StreamEventType.ERROR,
                        "message": str(exc),
                        "detail": detail,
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
    "/v1/sessions/{session_id}/turn/stop",
    operation_id="stop_turn",
    summary="Stop an in-flight text turn",
    tags=["turn"],
)
def stop_turn(session_id: str) -> dict:
    """Cooperatively cancel the active ReAct turn for this session (if any).

    Sets a process-local stop flag checked between LLM chunks and agent/tool
    steps. The streaming turn ends with a `cancelled` event (not `final`).
    Returns `stopped=false` when no in-flight turn is registered in this process.
    """
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id required")
    stopped = request_turn_stop(sid)
    return {"ok": True, "session_id": sid, "stopped": bool(stopped)}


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

    _log_request_body("POST /v1/sessions", req)
    sid = (req.session_id or "").strip() or str(uuid.uuid4())
    try:
        cfg = get_turn_service().session.create_session(
            session_id=sid,
            system_prompt=req.system_prompt,
            mcp_servers=req.mcp_servers.root,
            bound_mcp_tools=req.bound_mcp_tools.root,
            max_messages=req.max_messages,
            memory_enabled=req.memory_enabled,
            ltm_enabled=req.ltm_enabled,
            compress_prompt=req.compress_prompt,
            compress=req.compress.model_dump(),
            middle_n=req.middle_n,
            context_window_budget=req.context_window_budget,
            mid_turn_checkpoint_every_n=req.mid_turn_checkpoint_every_n,
            mid_turn_checkpoint_min_interval_s=req.mid_turn_checkpoint_min_interval_s,
            bridges=req.bridges.model_dump(),
            hooks_enabled=req.hooks_enabled,
            max_llm_calls=req.max_llm_calls,
            overwrite=bool(req.overwrite),
        )
    except SessionExistsError:
        cfg = get_turn_service().session.get_session_config(sid)
        if cfg is None:
            raise HTTPException(
                status_code=409, detail=f"session already exists: {sid}"
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CreateSessionResponse(
        session_id=cfg.session_id,
        mcp_servers=McpServers(cfg.mcp_servers),
        bound_mcp_tools=BoundMcpTools(cfg.bound_mcp_tools or {}),
        max_messages=cfg.max_messages,
        memory_enabled=cfg.memory_enabled,
        ltm_enabled=cfg.ltm_enabled,
        compress_prompt=cfg.compress_prompt,
        compress=CompressTemplatesIn(**cfg.compress.to_dict()),
        middle_n=int(cfg.middle_n or 0),
        context_window_budget=int(cfg.context_window_budget or 0),
        mid_turn_checkpoint_every_n=int(cfg.mid_turn_checkpoint_every_n),
        mid_turn_checkpoint_min_interval_s=float(
            cfg.mid_turn_checkpoint_min_interval_s
        ),
        bridges=BridgesConfigIn(**cfg.bridges.to_dict()),
        hooks_enabled=bool(cfg.hooks_enabled),
        max_llm_calls=int(cfg.max_llm_calls or 0),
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
        bound_mcp_tools=BoundMcpTools(cfg.bound_mcp_tools or {}),
        max_messages=cfg.max_messages,
        memory_enabled=cfg.memory_enabled,
        ltm_enabled=cfg.ltm_enabled,
        compress_prompt=cfg.compress_prompt,
        compress=CompressTemplatesIn(**cfg.compress.to_dict()),
        middle_n=int(cfg.middle_n or 0),
        context_window_budget=int(cfg.context_window_budget or 0),
        mid_turn_checkpoint_every_n=int(cfg.mid_turn_checkpoint_every_n),
        mid_turn_checkpoint_min_interval_s=float(
            cfg.mid_turn_checkpoint_min_interval_s
        ),
        bridges=BridgesConfigIn(**cfg.bridges.to_dict()),
        hooks_enabled=bool(cfg.hooks_enabled),
        max_llm_calls=int(cfg.max_llm_calls or 0),
    )


class SessionFileOut(BaseModel):
    file_id: str
    name: str
    mime: str
    size: int = 0
    status: str = "active"
    created_at: str = ""
    url: str = ""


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




@app.get(
    "/v1/sessions/{session_id}/files",
    response_model=SessionFileListResponse,
    operation_id="list_session_files",
    summary="List session file metadata stubs (no binaries)",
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
    """Approve or reject a paused MCP confirmation; NDJSON like `/v1/turn/stream`.

    Sample finish line after approve (same shape as turn stream `final`):

    ```json
    {"type":"final","reply":"Booked.","session_id":"sess_123","turn_id":"6f2c1a8e-3b9d-4e1f-9a20-112233445566","input_tokens":220,"output_tokens":12,"total_tokens":232,"context_used":4100,"context_budget":8900,"fill":0.4607,"cost":0.0008}
    ```

    `cost_breakdown` is provider-specific and omitted from samples.
    """
    from fastapi import HTTPException

    _log_request_body("POST /v1/turn/resume", req)
    mcp_headers = _mcp_headers_or_400(
        req.mcp_key_alias, req.mcp_credentials, req.mcp_headers
    )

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
                    llm=req.llm,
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
                elif result.status == CheckpointStatus.CANCELLED:
                    q.put(
                        {
                            "type": StreamEventType.CANCELLED,
                            "session_id": result.session_id,
                            "reply": result.reply or "",
                            **_usage_fields(result),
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
