"""OpenAI-style tool schemas + direct invoke for live / realtime voice."""

from __future__ import annotations

import json
from typing import Any

from harness.runtime import current_session_id, current_user_id
from harness.tools import get_agent_tools


def _json_schema_for(tool) -> dict[str, Any]:
    js: dict[str, Any] | None = None
    if hasattr(tool, "get_input_jsonschema"):
        try:
            js = tool.get_input_jsonschema()
        except Exception:  # noqa: BLE001
            js = None
    if js is None and getattr(tool, "args_schema", None) is not None:
        schema = tool.args_schema
        if hasattr(schema, "model_json_schema"):
            js = schema.model_json_schema()
        elif hasattr(schema, "schema"):
            js = schema.schema()
    js = dict(js or {"type": "object", "properties": {}})
    # OpenAI function parameters: strip meta that confuses some models
    js.pop("title", None)
    js.pop("$defs", None)
    js.pop("definitions", None)
    if "type" not in js:
        js["type"] = "object"
    if "properties" not in js:
        js["properties"] = {}
    return js


def list_openai_tools() -> list[dict[str, Any]]:
    """Realtime / ChatCompletions function tool definitions."""
    out: list[dict[str, Any]] = []
    for tool in get_agent_tools():
        out.append(
            {
                "type": "function",
                "name": tool.name,
                "description": (tool.description or "").strip(),
                "parameters": _json_schema_for(tool),
            }
        )
    return out


def invoke_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    session_id: str = "",
    user_id: str = "",
) -> str:
    """Run a harness tool by name with session/user context bound."""
    tools = {t.name: t for t in get_agent_tools()}
    tool = tools.get((name or "").strip())
    if tool is None:
        return json.dumps(
            {
                "ok": False,
                "error": "UNKNOWN_TOOL",
                "hint": f"Unknown tool {name!r}",
                "tools": sorted(tools),
            }
        )
    sid = (session_id or "").strip()
    uid = (user_id or "").strip()
    tok_s = current_session_id.set(sid)
    tok_u = current_user_id.set(uid)
    try:
        args = arguments if isinstance(arguments, dict) else {}
        result = tool.invoke(args)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)})
    finally:
        current_user_id.reset(tok_u)
        current_session_id.reset(tok_s)
