"""Bind selected MCP tools as first-class LangChain tools (F2 / tools=)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.tools import StructuredTool

logger = logging.getLogger(__name__)


def _input_schema(desc: Mapping[str, Any]) -> dict[str, Any]:
    raw = desc.get("inputSchema")
    if raw is None:
        raw = desc.get("input_schema")
    if not isinstance(raw, dict):
        return {"type": "object", "properties": {}}
    schema = dict(raw)
    schema.setdefault("type", "object")
    if "properties" not in schema and schema.get("type") == "object":
        schema["properties"] = {}
    return schema


def _execute_bound_mcp(server: str, tool_name: str, arguments: dict[str, Any]) -> str:
    """Same gate path as call_mcp_tool: allowlist, validate, HITL, then call."""
    from harness.hitl import (
        ConfirmationRequired,
        PendingConfirmation,
        needs_confirmation,
    )
    from harness.tools.mcp_client import get_mcp_client
    from harness.turn_scope import (
        active_approval_mode,
        active_mcp_tools,
        mcp_tool_allowed,
        mcp_tools_as_jsonable,
    )

    client = get_mcp_client()
    name = (server or "").strip()
    tool = (tool_name or "").strip()
    if not name or not tool:
        return json.dumps(
            {
                "ok": False,
                "error": "SERVER_AND_TOOL_REQUIRED",
                "servers": client.list_server_names(),
            }
        )
    if not mcp_tool_allowed(name, tool):
        return json.dumps(
            {
                "ok": False,
                "error": "TOOL_NOT_AVAILABLE_THIS_TURN",
                "retry": False,
                "server": name,
                "tool": tool,
                "allowed": mcp_tools_as_jsonable(active_mcp_tools()),
                "message": (
                    "Tool not available in current turn; do not retry it. "
                    "Use an allowed tool or continue without it."
                ),
            }
        )
    args = dict(arguments or {})
    try:
        client.validate_tool_arguments(name, tool, args)
    except ValueError as exc:
        return json.dumps(
            {
                "ok": False,
                "error": "INVALID_ARGUMENTS",
                "message": str(exc),
            }
        )
    category = client.classify_tool(name, tool)
    mode = active_approval_mode()
    if needs_confirmation(category, mode):
        raise ConfirmationRequired(
            PendingConfirmation.create(
                server=name,
                tool_name=tool,
                arguments=args,
                category=category,
            )
        )
    try:
        return client.call_tool(name, tool, args)
    except ConfirmationRequired:
        raise
    except Exception as exc:  # noqa: BLE001
        detail = str(exc)
        subs = getattr(exc, "exceptions", None)
        if subs:
            detail = "; ".join(f"{type(s).__name__}: {s}" for s in subs)
        return json.dumps({"ok": False, "error": detail})


def build_bound_mcp_tools(
    bound: Mapping[str, Sequence[str]] | None,
    *,
    client: Any | None = None,
) -> list[StructuredTool]:
    """Fetch MCP schemas and wrap each bound tool as a StructuredTool.

    Tool names are used as-is (caller owns uniqueness). Missing catalog entries
    raise ValueError. Empty / omitted bound map → [].
    """
    mapping = {
        str(server).strip(): tuple(
            str(t).strip() for t in (tools or []) if str(t).strip()
        )
        for server, tools in dict(bound or {}).items()
        if str(server).strip()
    }
    mapping = {k: v for k, v in mapping.items() if v}
    if not mapping:
        return []

    if client is None:
        from harness.tools.mcp_client import get_mcp_client

        client = get_mcp_client()

    out: list[StructuredTool] = []
    seen: set[str] = set()
    for server, names in mapping.items():
        try:
            listed = client.list_tools(server)
        except Exception as exc:  # noqa: BLE001
            detail = str(exc)
            subs = getattr(exc, "exceptions", None)
            if subs:
                detail = "; ".join(f"{type(s).__name__}: {s}" for s in subs)
            raise ValueError(
                f"Failed to list MCP tools for bound server {server!r}: {detail}"
            ) from exc
        catalog = {
            str(item.get("name") or "").strip(): item
            for item in listed
            if str(item.get("name") or "").strip()
        }
        for tool_name in names:
            if tool_name in seen:
                logger.warning(
                    "bound MCP tool name %r repeated; later binding wins", tool_name
                )
                out = [t for t in out if t.name != tool_name]
            seen.add(tool_name)
            desc = catalog.get(tool_name)
            if desc is None:
                available = sorted(catalog)
                raise ValueError(
                    f"bound MCP tool {server!r}/{tool_name!r} not found. "
                    f"Available: {available}"
                )
            schema = _input_schema(desc)
            description = str(desc.get("description") or tool_name).strip() or tool_name

            def _run(
                _server: str = server,
                _tool: str = tool_name,
                **kwargs: Any,
            ) -> str:
                return _execute_bound_mcp(_server, _tool, dict(kwargs))

            out.append(
                StructuredTool.from_function(
                    func=_run,
                    name=tool_name,
                    description=description,
                    args_schema=schema,
                    infer_schema=False,
                )
            )
    return out
