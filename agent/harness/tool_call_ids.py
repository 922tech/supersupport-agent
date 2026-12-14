"""Normalize streamed tool-call ids (providers may re-send id on every chunk)."""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping

# OpenAI / OpenRouter Responses-style hard limit observed in provider errors.
MAX_TOOL_CALL_ID_LEN = 64


def normalize_tool_call_id(
    value: str | None,
    *,
    max_len: int = MAX_TOOL_CALL_ID_LEN,
) -> str:
    """Collapse ids corrupted by chunk merge concatenating the same id.

    Some upstreams re-attach the tool-call ``id`` on every stream delta. LangChain
    ``AIMessageChunk + AIMessageChunk`` then concatenates those strings into one
    oversized id (e.g. 29 chars × N). Providers reject ``call_id`` longer than 64.
    """
    s = str(value or "").strip()
    if not s:
        return ""
    if len(s) <= max_len:
        return s

    n = len(s)
    # Prefer the smallest unit that tiles the whole string (pure repetition).
    for size in range(1, (n // 2) + 1):
        if n % size != 0:
            continue
        unit = s[:size]
        if unit and s == unit * (n // size):
            return unit if len(unit) <= max_len else unit[:max_len]

    # Not a clean repeat: keep a stable prefix so AIMessage/ToolMessage still match
    # if both sides run through this helper.
    return s[:max_len]


def normalize_tool_calls(tool_calls: list[Any] | None) -> list[Any]:
    """Return tool_calls with normalized ``id`` fields (dicts copied when changed)."""
    if not tool_calls:
        return []
    out: list[Any] = []
    for tc in tool_calls:
        if isinstance(tc, Mapping):
            raw_id = tc.get("id")
            new_id = normalize_tool_call_id(
                None if raw_id is None else str(raw_id)
            )
            if new_id == raw_id or (raw_id is None and not new_id):
                out.append(tc)
                continue
            if isinstance(tc, MutableMapping):
                copied = dict(tc)
            else:
                copied = dict(tc)
            copied["id"] = new_id
            out.append(copied)
            continue
        raw_id = getattr(tc, "id", None)
        new_id = normalize_tool_call_id(None if raw_id is None else str(raw_id))
        if new_id == raw_id or (raw_id is None and not new_id):
            out.append(tc)
            continue
        try:
            # LangChain ToolCall is often a TypedDict-like / dict already handled.
            copied = dict(tc)  # type: ignore[arg-type]
            copied["id"] = new_id
            out.append(copied)
        except Exception:  # noqa: BLE001
            out.append(tc)
    return out
