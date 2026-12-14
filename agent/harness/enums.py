"""Shared harness enums (StrEnum so values serialize as plain strings)."""

from __future__ import annotations

from enum import StrEnum


class ApprovalMode(StrEnum):
    CONFIRM = "confirm"
    AUTO = "auto"


# Sentinel in TurnRequest.mcp_tools / TurnScope — allow every MCP tool name.
MCP_TOOLS_ALL = "all"


class CheckpointStatus(StrEnum):
    """Durable turn / checkpoint lifecycle (OpenSearch + TurnResult)."""

    COMPLETE = "complete"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    SUPERSEDED = "superseded"
    RUNNING = "running"
    CANCELLED = "cancelled"


class StreamEventType(StrEnum):
    """NDJSON event ``type`` values on /v1/turn/stream and resume."""

    STATUS = "status"
    TOKEN = "token"
    TOKEN_CLEAR = "token_clear"
    USAGE = "usage"
    CHECKPOINT = "checkpoint"
    AUDIO_START = "audio.start"
    AUDIO = "audio"
    AUDIO_END = "audio.end"
    AUDIO_ABORT = "audio.abort"
    CONFIRMATION_REQUIRED = "confirmation_required"
    TOOL_TIMED_OUT = "tool_timed_out"
    PAUSED = "paused"
    FINAL = "final"
    ERROR = "error"
    CANCELLED = "cancelled"
