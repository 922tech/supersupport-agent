"""
All harness tools live in this file (decorated functions) for easy review.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool

from harness.config import get_settings
from harness.repos.memory import FileSessionMemoryRepository
from harness.runtime import current_session_id
from harness.token_budget import TokenBudget

Target = Literal["user", "agent"]
Op = Literal["append", "patch"]


def _memory_repo() -> FileSessionMemoryRepository:
    return FileSessionMemoryRepository()


def _budget_for(target: str) -> int:
    s = get_settings()
    return s.budget_user_md if target == "user" else s.budget_agent_md


@tool
def memory_edit(
    target: Target,
    op: Op,
    text: str,
    find: str | None = None,
) -> str:
    """Edit session memory file USER.md (target=user) or AGENT.md (target=agent).

    op=append: append text at end.
    op=patch: replace exact substring `find` with `text` (find required, must be unique).
    If the result would exceed the file token budget, returns MEMORY_TOO_LONG and does not write —
    then patch/replace a larger existing section instead of appending more.
    """
    session_id = current_session_id.get()
    if not session_id:
        return json.dumps(
            {"ok": False, "error": "NO_SESSION", "hint": "Internal: session missing"}
        )

    repo = _memory_repo()
    current = repo.read(session_id, target)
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

    repo.write(session_id, target, new_content)
    return json.dumps(
        {
            "ok": True,
            "target": target,
            "op": op,
            "tokens_used": used,
            "tokens_max": max_tokens,
        }
    )


@tool
def memory_read(target: Target) -> str:
    """Read the current session USER.md (user) or AGENT.md (agent) memory file."""
    session_id = current_session_id.get()
    if not session_id:
        return ""
    return _memory_repo().read(session_id, target) or ""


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
    from kb.retriever import OpenSearchKbRetriever

    meta = {}
    if page_name:
        meta["page_name"] = page_name
    q = (query or "").strip() or None
    if not q and not meta:
        return json.dumps({"ok": False, "error": "EMPTY_QUERY", "hits": []})
    try:
        hits = OpenSearchKbRetriever().retrieve(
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

    Use when the user refers to something said earlier that may be outside the
    recent context window. Returns ranked matching turns with role and content.
    Does not search other sessions or the product knowledge base (use retrieve_kb).
    """
    session_id = current_session_id.get()
    if not session_id:
        return json.dumps(
            {"ok": False, "error": "NO_SESSION", "hits": []}
        )
    q = (query or "").strip()
    if not q:
        return json.dumps(
            {"ok": False, "error": "EMPTY_QUERY", "hits": []}
        )
    from harness.repos.history import OpenSearchHistoryRepository

    try:
        hits = OpenSearchHistoryRepository().search_session(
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
    from kb.retriever import OpenSearchKbRetriever

    try:
        pages = OpenSearchKbRetriever().list_pages()
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error": str(exc), "pages": []})
    return json.dumps({"ok": True, "pages": pages}, ensure_ascii=False)


ALL_TOOLS = [memory_edit, memory_read, list_pages, retrieve_kb, search_session]

