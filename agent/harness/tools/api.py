"""OpenAI-style tool schemas + direct invoke for live / realtime voice."""

from __future__ import annotations

import json
from typing import Any

from harness.enums import ApprovalMode
from harness.hitl import ConfirmationRequired
from harness.turn_scope import TurnScope, bind_turn_scope, make_turn_scope
from harness.tools.catalog import get_agent_tools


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


def list_openai_tools(*, memory_enabled: bool | None = None) -> list[dict[str, Any]]:
    """Realtime / ChatCompletions function tool definitions.

    When memory_enabled is omitted, use the bound TurnScope flag (default True).
    """
    if memory_enabled is None:
        from harness.turn_scope import get_turn_scope

        scope = get_turn_scope()
        memory_enabled = True if scope is None else bool(scope.memory_enabled)
    out: list[dict[str, Any]] = []
    for tool in get_agent_tools(memory_enabled=bool(memory_enabled)):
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
    approval_mode: ApprovalMode | str | None = None,
    turn_scope: TurnScope | None = None,
) -> str:
    """Run a harness tool by name with TurnScope bound."""
    if turn_scope is not None:
        scope = turn_scope
    else:
        memory_on = True
        sid = (session_id or "").strip()
        if sid:
            from harness.session import get_harness_session

            cfg = get_harness_session().get_session_config(sid)
            if cfg is not None:
                memory_on = bool(cfg.memory_enabled)
        scope = make_turn_scope(
            session_id=session_id,
            user_id=user_id,
            approval_mode=approval_mode,
            memory_enabled=memory_on,
        )
    tools = {
        t.name: t
        for t in get_agent_tools(memory_enabled=bool(scope.memory_enabled))
    }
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
    with bind_turn_scope(scope):
        args = arguments if isinstance(arguments, dict) else {}
        try:
            result = tool.invoke(args)
        except ConfirmationRequired as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": "CONFIRMATION_REQUIRED",
                    "pending": exc.pending.to_dict(),
                },
                ensure_ascii=False,
            )
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)
