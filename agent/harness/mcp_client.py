"""MCP HTTP client: named servers, list/call on demand (not bound into the LLM tool list)."""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any

from harness.runtime import current_session_id, current_user_id

logger = logging.getLogger(__name__)


def _nest_base() -> str:
    return (
        os.environ.get("NEST_HTTP_URL")
        or os.environ.get("VOICE_API_URL")
        or "http://127.0.0.1:3002"
    ).rstrip("/")


def _harness_key() -> str:
    return (os.environ.get("HARNESS_API_KEY") or "").strip()


def mcp_servers() -> dict[str, str]:
    """Registry of MCP server name → HTTP endpoint.

    Names only are advertised in the system prompt; tools are fetched via
    list_mcp_tools(server=...).
    """
    intro = (
        os.environ.get("INTRO_CALLS_MCP_URL")
        or f"{_nest_base()}/mcp/intro-calls"
    )
    # Optional JSON override: {"intro-calls":"http://...","other":"http://..."}
    raw = (os.environ.get("MCP_SERVERS_JSON") or "").strip()
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and data:
                return {str(k): str(v) for k, v in data.items() if k and v}
        except Exception as exc:  # noqa: BLE001
            logger.warning("MCP_SERVERS_JSON invalid: %s", exc)
    return {"intro-calls": intro}


def list_server_names() -> list[str]:
    return sorted(mcp_servers().keys())


def mcp_request(
    server: str,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    name = (server or "").strip()
    url = mcp_servers().get(name)
    if not url:
        raise ValueError(
            f"Unknown MCP server {name!r}. Known: {', '.join(list_server_names()) or '(none)'}"
        )
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params or {},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = _harness_key()
    if key:
        headers["X-Harness-Key"] = key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if "error" in body and body["error"]:
        raise RuntimeError(str(body["error"]))
    return body.get("result") or {}


def _inject_context(arguments: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in arguments.items() if v is not None}
    sid = (current_session_id.get() or "").strip()
    uid = (current_user_id.get() or "").strip()
    if sid and not out.get("session_id"):
        out["session_id"] = sid
    if uid and not out.get("user_id"):
        out["user_id"] = uid
    return out


def list_tools(server: str) -> list[dict[str, Any]]:
    name = (server or "").strip()
    mcp_request(
        name,
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "supersupport-harness", "version": "0.1.0"},
        },
    )
    listed = mcp_request(name, "tools/list")
    tools = listed.get("tools") or []
    return [t for t in tools if isinstance(t, dict)]


def call_tool(
    server: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> str:
    name = (server or "").strip()
    tool = (tool_name or "").strip()
    if not tool:
        raise ValueError("tool_name is required")
    args = _inject_context(dict(arguments or {}))
    result = mcp_request(
        name, "tools/call", {"name": tool, "arguments": args}
    )
    content = result.get("content") or []
    texts = [
        c.get("text", "")
        for c in content
        if isinstance(c, dict) and c.get("type") == "text"
    ]
    text = "\n".join(t for t in texts if t) or json.dumps(result)
    if result.get("isError"):
        return json.dumps({"ok": False, "error": text})
    return text
