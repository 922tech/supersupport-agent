"""
All harness tools live in this file (decorated functions) for easy review.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool

from harness.config import get_settings
from harness.clients import get_history_repo, get_kb_retriever, get_memory_repo
from harness.tools.ledger import ledger_get, ledger_set, ledger_unset
from harness.turn_scope import active_session_id, active_user_id
from harness.token_budget import TokenBudget

Target = Literal["user", "agent"]
Op = Literal["append", "patch"]


def _memory_repo():
    return get_memory_repo()


def _budget_for(target: str) -> int:
    s = get_settings()
    return s.budget_user_md if target == "user" else s.budget_agent_md


def _ids_for(target: str) -> tuple[str, str] | str:
    """Return (session_id, user_id) or an error JSON string.

    USER.md and AGENT.md are both keyed by user_id (cross-session).
    """
    session_id = active_session_id()
    user_id = active_user_id()
    if not user_id:
        label = "USER.md" if target == "user" else "AGENT.md"
        return json.dumps(
            {
                "ok": False,
                "error": "NO_USER",
                "hint": f"Internal: user id missing for {label}",
            }
        )
    return session_id or "", user_id


@tool
def memory_edit(
    target: Target,
    op: Op,
    text: str,
    find: str | None = None,
) -> str:
    """Edit USER.md (target=user) or AGENT.md (target=agent). Both are durable per user across sessions.

    op=append: append text at end.
    op=patch: replace exact substring `find` with `text` (find required, must be unique).
    If the result would exceed the file token budget, returns MEMORY_TOO_LONG and does not write —
    then patch/replace a larger existing section instead of appending more.
    """
    ids = _ids_for(target)
    if isinstance(ids, str):
        return ids
    session_id, user_id = ids

    repo = _memory_repo()
    current = repo.read(session_id, target, user_id=user_id)
    max_tokens = _budget_for(target)

    if op == "append":
        piece = (text or "").strip()
        if not piece:
            return json.dumps(
                {"ok": False, "error": "EMPTY_TEXT", "hint": "append text is empty"}
            )
        if not current:
            new_content = piece + '\n'
        else:
            new_content = current.rstrip() + '\n' + piece + '\n'
    elif op == "patch":
        if not find:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FIND_REQUIRED",
                    "hint": "patch requires find=exact substring to replace",
                }
            )
        count = current.count(find)
        if count == 0:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FIND_NOT_FOUND",
                    "hint": "find string not present; use a larger exact span",
                }
            )
        if count > 1:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FIND_AMBIGUOUS",
                    "hint": "find matched multiple times; use a longer unique span",
                }
            )
        new_content = current.replace(find, text, 1)
    else:
        return json.dumps({"ok": False, "error": "BAD_OP", "hint": "use append or patch"})

    used = TokenBudget.estimate(new_content)
    if used > max_tokens:
        return json.dumps(
            {
                "ok": False,
                "error": "MEMORY_TOO_LONG",
                "tokens_used": used,
                "tokens_max": max_tokens,
                "hint": (
                    "Result exceeds memory budget. Do not append. "
                    "Call memory_edit with op=patch and replace a larger existing section "
                    "with a shorter compressed version."
                ),
            }
        )

    repo.write(session_id, target, new_content, user_id=user_id)
    return json.dumps(
        {
            "ok": True,
            "target": target,
            "op": op,
            "tokens_used": used,
            "tokens_max": max_tokens,
            "scope": "user",
        }
    )


@tool
def memory_read(target: Target) -> str:
    """Read USER.md or AGENT.md (both per user across sessions)."""
    ids = _ids_for(target)
    if isinstance(ids, str):
        return ""
    session_id, user_id = ids
    return _memory_repo().read(session_id, target, user_id=user_id) or ""


@tool
def retrieve_kb(
    query: str = "",
    page_name: str | None = None,
    top_k: int = 5,
) -> str:
    """Search the ClientServe.ai product knowledge base for relevant snippets.

    Provide a natural-language query and/or page_name (from list_pages).
    Retrieval uses metadata, full-text, and/or vector similarity — any one signal
    is enough. May be called in parallel with list_pages in the same step.
    Returns ranked snippets with page metadata.
    """
    meta = {}
    if page_name:
        meta["page_name"] = page_name
    q = (query or "").strip() or None
    if not q and not meta:
        return json.dumps({"ok": False, "error": "EMPTY_QUERY", "hits": []})
    try:
        hits = get_kb_retriever().retrieve(
            query=q, metadata=meta or None, top_k=max(1, min(int(top_k), 20))
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "hits": []})
    payload = [
        {
            "chunk_id": h.chunk_id,
            "score": h.score,
            "page_name": h.metadata.get("page_name", ""),
            "page_description": h.metadata.get("page_description", ""),
            "text": h.text,
        }
        for h in hits
    ]
    return json.dumps({"ok": True, "hits": payload}, ensure_ascii=False)



@tool
def search_session(query: str, top_k: int = 5) -> str:
    """Search earlier turns in the current chat session (full-text over history).

    Returns matching turns with role and content (including full prior tool outputs).
    Does not search other sessions or the knowledge base.
    To fetch a stubbed tool result from context, pass query as ref=<turn_id>.
    Use ONLY when user has referred to something about past BUT you cannot see it right now
        "conversations: 'what did we do about X', 'where did we leave Y', 'did you do Z'" (whilst you dont know about X,Y,Z)
    """
    session_id = active_session_id()
    if not session_id:
        return json.dumps(
            {"ok": False, "error": "NO_SESSION", "hits": []}
        )
    q = (query or "").strip()
    if not q:
        return json.dumps(
            {"ok": False, "error": "EMPTY_QUERY", "hits": []}
        )
    try:
        hits = get_history_repo().search_session(
            session_id, q, top_k=max(1, min(int(top_k), 20))
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "hits": []})

    payload = [
        {
            "turn_index": m.turn_index,
            "role": m.role,
            "content": m.content,
            "turn_id": m.turn_id,
            "tool_name": m.tool_name,
            "tool_call_id": m.tool_call_id,
            "created_at": m.created_at,
            "score": score,
        }
        for m, score in hits
    ]
    return json.dumps(
        {"ok": True, "session_id": session_id, "hits": payload},
        ensure_ascii=False,
    )



@tool
def list_pages() -> str:
    """List knowledge-base pages (page_name + short description) for ClientServe.ai.

    Use when the user asks about ClientServe.ai / product topics and you need a
    catalog of available docs before or alongside retrieve_kb. You may call
    list_pages and retrieve_kb together in the same step (parallel tool calls).
    Then call retrieve_kb with query and/or page_name for the pages you need.
    """
    try:
        pages = get_kb_retriever().list_pages()
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "pages": []})
    return json.dumps({"ok": True, "pages": pages}, ensure_ascii=False)


@tool
def list_mcp_tools(server: str) -> str:
    """List tools available on a named MCP server (name + description + input schema).

    `server` is a registered name or an http(s) MCP URL.
    Call this before call_mcp_tool when you need the exact tool names/arguments.
    """
    from harness.tools.mcp_client import get_mcp_client

    client = get_mcp_client()
    name = (server or "").strip()
    if not name:
        return json.dumps(
            {
                "ok": False,
                "error": "SERVER_REQUIRED",
                "servers": client.list_server_names(),
            }
        )
    try:
        tools = client.list_tools(name)
    except Exception as exc:  # noqa: BLE001
        detail = str(exc)
        subs = getattr(exc, "exceptions", None)
        if subs:
            detail = "; ".join(f"{type(s).__name__}: {s}" for s in subs)
        return json.dumps(
            {
                "ok": False,
                "error": detail,
                "servers": client.list_server_names(),
            }
        )
    from harness.turn_scope import active_mcp_tools, mcp_tool_allowed, mcp_tools_as_jsonable

    allowed = active_mcp_tools()
    payload = []
    for item in tools:
        tool_name = str(item.get("name") or "")
        if tool_name and not mcp_tool_allowed(name, tool_name):
            continue
        entry = {
            "name": item.get("name"),
            "description": item.get("description"),
            "inputSchema": item.get("inputSchema"),
        }
        if item.get("annotations") is not None:
            entry["annotations"] = item.get("annotations")
        if item.get("_meta") is not None:
            entry["_meta"] = item.get("_meta")
        payload.append(entry)
    from harness.enums import MCP_TOOLS_ALL

    body: dict[str, object] = {"ok": True, "server": name, "tools": payload}
    if MCP_TOOLS_ALL not in allowed:
        body["allowed_mcp_tools"] = list(allowed)
    return json.dumps(body, ensure_ascii=False)


@tool
def call_mcp_tool(server: str, tool_name: str, arguments_json: str = "{}") -> str:
    """Invoke a tool on a named MCP server.

    `server` is a registered name or an http(s) MCP URL.
    Use list_mcp_tools(server) first to see tool names and argument schemas.
    arguments_json: JSON object string of tool arguments (not a Python dict).
    Non-read tools pause for confirmation when approval_mode=confirm.
    """
    from harness.hitl import (
        ConfirmationRequired,
        PendingConfirmation,
        needs_confirmation,
    )
    from harness.tools.mcp_client import get_mcp_client
    from harness.turn_scope import active_approval_mode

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
    from harness.turn_scope import (
        active_mcp_tools,
        mcp_tool_allowed,
        mcp_tools_as_jsonable,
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

    raw = (arguments_json or "").strip() or "{}"
    try:
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise ValueError("arguments_json must be a JSON object")
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": f"BAD_ARGUMENTS_JSON: {exc}"})

    # Validate before pause/execute so bad args never create a confirmation.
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



@tool
def files_list() -> str:
    """List files uploaded for this session (name, mime, size, file_id).

    Use before deciding how to process a user upload. Pass file_id to
    read_file_text or files_delete. Precision facts stay in ledger_get — this
    list is only the session ``files`` map.
    """
    session_id = active_session_id()
    if not session_id:
        return json.dumps({"ok": False, "error": "NO_SESSION", "files": []})
    try:
        from harness.clients import get_ledger_repo

        doc = get_ledger_repo().get(session_id)
        files = []
        for fid, meta in sorted(doc.files.items(), key=lambda kv: kv[0]):
            if meta.status != "active":
                continue
            item = meta.model_dump()
            item["file_id"] = fid
            files.append(item)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "files": []})
    return json.dumps(
        {"ok": True, "session_id": session_id, "files": files},
        ensure_ascii=False,
    )


@tool
def read_file_text(file_id: str, max_chars: int = 50000) -> str:
    """Read a session file as UTF-8 text (text/*, json, csv, markdown, etc.).

    For images/PDFs/audio use a dedicated tool when available — do not call this
    on binary mime types. max_chars truncates large files.
    """
    session_id = active_session_id()
    if not session_id:
        return json.dumps({"ok": False, "error": "NO_SESSION"})
    fid = (file_id or "").strip()
    if not fid:
        return json.dumps({"ok": False, "error": "FILE_ID_REQUIRED"})
    try:
        from harness.clients import get_file_store, get_ledger_repo

        doc = get_ledger_repo().get(session_id)
        meta = doc.files.get(fid)
        if meta is None or meta.status != "active":
            return json.dumps({"ok": False, "error": "NOT_FOUND", "file_id": fid})
        data = get_file_store().get(session_id, fid)
    except FileNotFoundError:
        return json.dumps({"ok": False, "error": "NOT_FOUND", "file_id": fid})
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "file_id": fid})
    mime = (meta.mime or "").lower()
    textish = (
        mime.startswith("text/")
        or mime in {"application/json", "application/xml", "application/csv"}
        or mime.endswith("+json")
        or mime.endswith("+xml")
        or meta.name.lower().endswith(
            (".txt", ".md", ".csv", ".json", ".xml", ".log", ".yaml", ".yml")
        )
    )
    if not textish:
        return json.dumps(
            {
                "ok": False,
                "error": "UNSUPPORTED_MIME",
                "file_id": fid,
                "mime": meta.mime,
                "hint": "use an image/pdf/audio tool for this file",
            }
        )
    try:
        body = data.decode("utf-8")
    except UnicodeDecodeError:
        body = data.decode("utf-8", errors="replace")
    limit = max(1, min(int(max_chars or 50000), 200_000))
    truncated = len(body) > limit
    if truncated:
        body = body[:limit]
    return json.dumps(
        {
            "ok": True,
            "file_id": fid,
            "name": meta.name,
            "mime": meta.mime,
            "truncated": truncated,
            "text": body,
        },
        ensure_ascii=False,
    )


@tool
def files_delete(file_id: str) -> str:
    """Mark a session file for deletion (soft-delete). Leaves precision ledger alone."""
    session_id = active_session_id()
    if not session_id:
        return json.dumps({"ok": False, "error": "NO_SESSION"})
    fid = (file_id or "").strip()
    if not fid:
        return json.dumps({"ok": False, "error": "FILE_ID_REQUIRED"})
    try:
        from harness.clients import get_ledger_repo

        meta = get_ledger_repo().set_file_status(session_id, fid, "pending_delete")
    except ValueError as exc:
        return json.dumps(
            {"ok": False, "error": "BAD_FILE_ID", "hint": str(exc), "file_id": fid}
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "file_id": fid})
    if meta is None:
        return json.dumps({"ok": False, "error": "NOT_FOUND", "file_id": fid})
    return json.dumps(
        {"ok": True, "file_id": fid, "status": "pending_delete"},
        ensure_ascii=False,
    )



MEMORY_TOOL_NAMES = frozenset({"memory_edit", "memory_read"})

CORE_TOOLS = [
    memory_edit,
    ledger_get,
    ledger_set,
    ledger_unset,
    files_list,
    read_file_text,
    files_delete,
    list_pages,
    retrieve_kb,
    search_session,
    list_mcp_tools,
    call_mcp_tool,
]
ALL_TOOLS = CORE_TOOLS


def get_agent_tools(*, memory_enabled: bool = True):
    """Core tool list; omit memory tools when session memory is disabled.

    MCP actions stay on list/call_mcp_tool (allowlisted per turn via TurnScope).
    """
    tools = list(CORE_TOOLS)
    if memory_enabled:
        return tools
    return [t for t in tools if getattr(t, "name", None) not in MEMORY_TOOL_NAMES]
