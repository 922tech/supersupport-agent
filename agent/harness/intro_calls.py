"""LangChain tools that call Nest intro-calls MCP/HTTP API."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from langchain_core.tools import tool

from harness.runtime import current_session_id, current_user_id


def _nest_base() -> str:
    return (
        os.environ.get("NEST_HTTP_URL")
        or os.environ.get("VOICE_API_URL")
        or "http://127.0.0.1:3002"
    ).rstrip("/")


def _harness_key() -> str:
    return (os.environ.get("HARNESS_API_KEY") or "").strip()


def _mcp_call(name: str, arguments: dict) -> str:
    url = f"{_nest_base()}/mcp/intro-calls"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = _harness_key()
    if key:
        headers["X-Harness-Key"] = key
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return json.dumps(
            {"ok": False, "error": f"HTTP_{exc.code}", "detail": detail[:500]}
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc)})

    if "error" in body:
        return json.dumps({"ok": False, "error": body["error"]})
    result = body.get("result") or {}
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


@tool
def create_intro_call(
    email: str,
    availability: str,
    timezone: str,
    channel: str,
    notes: str = "",
) -> str:
    """Save an intro / discovery call request for the sales team.

    Call this AFTER you have collected:
      - best email
      - 2–3 availability windows
      - timezone
      - preferred meeting channel (Zoom, Google Meet, phone, etc.)

    Do not invent email or times. If anything is missing, ask for it first.
    Before calling this tool, check the meeting info with the user for approval
    """
    args = {
        "email": (email or "").strip(),
        "availability": (availability or "").strip(),
        "timezone": (timezone or "").strip(),
        "channel": (channel or "").strip(),
        "notes": (notes or "").strip(),
        "session_id": current_session_id.get() or "",
        "user_id": current_user_id.get() or "",
    }
    if not args["email"] or not args["availability"] or not args["timezone"] or not args["channel"]:
        return json.dumps(
            {
                "ok": False,
                "error": "MISSING_FIELDS",
                "hint": "Need email, availability, timezone, and channel",
            }
        )
    return _mcp_call("create_intro_call", args)
