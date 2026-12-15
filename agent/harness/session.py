"""Modality-agnostic session: context, tools, outbox workers. No graph / LiveKit."""

from __future__ import annotations

import json
import uuid
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from harness.checkpoint_worker import CheckpointJob, CheckpointPersistWorker
from harness.clients import (
    get_checkpoint_repo,
    get_history_repo,
    get_ledger_repo,
    get_ltm_repo,
    get_memory_repo,
    get_resume_claim_repo,
    get_session_config_repo,
)
from harness.bridge import BridgesConfig
from harness.config import MAX_VISIBLE_MESSAGES, get_settings
from harness.enums import MCP_TOOLS_ALL, ApprovalMode, CheckpointStatus
from harness.state import (
    AgentState,
    checkpoint_doc,
    floors_of,
)
from harness.hitl import PendingConfirmation, ResumeClaim
from harness.compress_templates import CompressTemplates, validate_compress_templates
from harness.context import ContextManager
from harness.history_worker import HistoryJob, HistoryPersistWorker, HistoryRow
from harness.ltm_worker import LtmJob, LtmUpdateWorker
from harness.repos.checkpoint import CheckpointRepository, ResumeClaimRepository
from harness.repos.history import HistoryRepository
from harness.repos.ltm import LongTermMemoryRepository
from harness.repos.memory import SessionMemoryRepository
from harness.repos.ledger import SessionLedgerRepository

logger = logging.getLogger(__name__)


_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.:@-]{1,128}$")


def normalize_session_id(session_id: str) -> str:
    sid = (session_id or "").strip()
    if not sid or not _SESSION_ID_RE.match(sid):
        raise ValueError("invalid session_id")
    return sid


def normalize_mcp_servers(raw: Mapping[str, Any] | None) -> dict[str, str]:
    """name → http(s) URL. Empty dict allowed (no MCP this session)."""
    if not raw:
        return {}
    out: dict[str, str] = {}
    for key, val in dict(raw).items():
        name = str(key).strip()
        url = str(val or "").strip().rstrip("/")
        if not name or not url:
            continue
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"mcp_servers[{name!r}] must be an http(s) URL")
        out[name] = url
    return out


class SessionExistsError(Exception):
    """Session config already exists in the store (not a filesystem error)."""


@dataclass
class SessionConfig:
    """Durable session bootstrap (F0 + MCP endpoints). Credentials are per-call."""

    session_id: str
    system_prompt: str = ""
    mcp_servers: dict[str, str] = field(default_factory=dict)
    # MCP tools bound as native LLM tools (F2 / tools=) for every turn.
    bound_mcp_tools: dict[str, list[str]] = field(default_factory=dict)
    # Max visible user+assistant messages before turns are rejected.
    max_messages: int = MAX_VISIBLE_MESSAGES
    # When False: no USER/AGENT.md in context, no memory_edit/memory_read tools.
    memory_enabled: bool = True
    # When False: no LTM fetch into context and no post-turn LTM enqueue.
    ltm_enabled: bool = True
    # Optional policy splice under the harness compression safety/preamble.
    compress_prompt: str = ""
    # Optional summarizer / F4 templates (empty field → prompts.py default).
    compress: CompressTemplates = field(default_factory=CompressTemplates)
    # Deprecated (ignored for folding); kept for API/OpenSearch roundtrip.
    middle_n: int = 0
    # Live middle token budget; 0 → server Settings.context_window_budget.
    context_window_budget: int = 0
    # Mid-turn running checkpoints during long ReAct loops.
    mid_turn_checkpoint_every_n: int = 3
    mid_turn_checkpoint_min_interval_s: float = 60.0
    # External reasoning (canvas) bindings; default inactive.
    bridges: BridgesConfig = field(default_factory=BridgesConfig)
    # Default for turns; turn payload may override / switch off.
    hooks_enabled: bool = True
    # Max LLM calls per turn default; 0 → server DEFAULT_MAX_LLM_CALLS.
    max_llm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "system_prompt": self.system_prompt,
            "mcp_servers": dict(self.mcp_servers),
            "bound_mcp_tools": {
                str(k): [str(t) for t in v]
                for k, v in dict(self.bound_mcp_tools or {}).items()
            },
            "max_messages": int(self.max_messages),
            "memory_enabled": bool(self.memory_enabled),
            "ltm_enabled": bool(self.ltm_enabled),
            "compress_prompt": self.compress_prompt or "",
            "compress": self.compress.to_dict()
            if isinstance(self.compress, CompressTemplates)
            else CompressTemplates.from_dict(self.compress).to_dict(),
            "middle_n": int(self.middle_n or 0),
            "context_window_budget": int(self.context_window_budget or 0),
            "mid_turn_checkpoint_every_n": int(self.mid_turn_checkpoint_every_n),
            "mid_turn_checkpoint_min_interval_s": float(
                self.mid_turn_checkpoint_min_interval_s
            ),
            "bridges": (
                self.bridges.to_dict()
                if isinstance(self.bridges, BridgesConfig)
                else BridgesConfig.from_mapping(self.bridges).to_dict()
            ),
            "hooks_enabled": bool(self.hooks_enabled),
            "max_llm_calls": int(self.max_llm_calls or 0),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionConfig:
        sid = normalize_session_id(str(data.get("session_id") or ""))
        servers_raw = data.get("mcp_servers")
        raw_max = data.get("max_messages", MAX_VISIBLE_MESSAGES)
        try:
            max_messages = int(raw_max)
        except (TypeError, ValueError):
            max_messages = MAX_VISIBLE_MESSAGES
        max_messages = max(1, max_messages)
        mem_raw = data.get("memory_enabled", True)
        if isinstance(mem_raw, str):
            memory_enabled = mem_raw.strip().lower() not in ("0", "false", "no", "off")
        else:
            memory_enabled = bool(mem_raw)
        ltm_raw = data.get("ltm_enabled", True)
        if isinstance(ltm_raw, str):
            ltm_enabled = ltm_raw.strip().lower() not in ("0", "false", "no", "off")
        else:
            ltm_enabled = bool(ltm_raw)
        try:
            middle_n = int(data.get("middle_n") or 0)
        except (TypeError, ValueError):
            middle_n = 0
        middle_n = max(0, middle_n)
        try:
            context_window_budget = int(data.get("context_window_budget") or 0)
        except (TypeError, ValueError):
            context_window_budget = 0
        context_window_budget = max(0, context_window_budget)
        try:
            every_n = int(data.get("mid_turn_checkpoint_every_n", 3))
        except (TypeError, ValueError):
            every_n = 3
        every_n = max(0, every_n)
        try:
            min_interval = float(
                data.get("mid_turn_checkpoint_min_interval_s", 60.0)
            )
        except (TypeError, ValueError):
            min_interval = 60.0
        min_interval = max(0.0, min_interval)
        try:
            raw_llm_cap = data.get("max_llm_calls", data.get("max_turns", 0))
            max_llm_calls_sess = int(raw_llm_cap or 0)
        except (TypeError, ValueError):
            max_llm_calls_sess = 0
        max_llm_calls_sess = max(0, max_llm_calls_sess)
        hooks_raw = data.get("hooks_enabled", True)
        if isinstance(hooks_raw, str):
            hooks_enabled = hooks_raw.strip().lower() not in (
                "0", "false", "no", "off"
            )
        else:
            hooks_enabled = bool(hooks_raw)
        from harness.turn_scope import normalize_bound_mcp_tools, bound_mcp_tools_as_jsonable

        bound_raw = data.get("bound_mcp_tools")
        try:
            bound_mcp_tools = bound_mcp_tools_as_jsonable(
                normalize_bound_mcp_tools(
                    bound_raw if isinstance(bound_raw, dict) else None
                )
            )
        except ValueError:
            bound_mcp_tools = {}

        return cls(
            session_id=sid,
            system_prompt=str(data.get("system_prompt") or ""),
            mcp_servers=normalize_mcp_servers(
                servers_raw if isinstance(servers_raw, dict) else {}
            ),
            bound_mcp_tools=bound_mcp_tools,
            max_messages=max_messages,
            memory_enabled=memory_enabled,
            ltm_enabled=ltm_enabled,
            compress_prompt=str(data.get("compress_prompt") or ""),
            compress=CompressTemplates.from_dict(
                data.get("compress") if isinstance(data.get("compress"), Mapping) else {}
            ),
            middle_n=middle_n,
            context_window_budget=context_window_budget,
            mid_turn_checkpoint_every_n=every_n,
            mid_turn_checkpoint_min_interval_s=min_interval,
            bridges=BridgesConfig.from_mapping(data.get("bridges")),
            hooks_enabled=hooks_enabled,
            max_llm_calls=max_llm_calls_sess,
        )



class HarnessSession:
    """Shared repos + workers + context + commit. Used by TurnService and LiveKit."""

    def __init__(
        self,
        history: HistoryRepository | None = None,
        memory: SessionMemoryRepository | None = None,
        ltm: LongTermMemoryRepository | None = None,
        checkpoint: CheckpointRepository | None = None,
        resume_claims: ResumeClaimRepository | None = None,
        history_worker: HistoryPersistWorker | None = None,
        ltm_worker: LtmUpdateWorker | None = None,
        checkpoint_worker: CheckpointPersistWorker | None = None,
        session_configs: Any | None = None,
        ledger: SessionLedgerRepository | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.history = history or get_history_repo()
        self.memory = memory or get_memory_repo()
        self.ltm = ltm if ltm is not None else get_ltm_repo()
        self.checkpoint = checkpoint or get_checkpoint_repo()
        self.resume_claims = resume_claims or get_resume_claim_repo()
        self.session_configs = session_configs or get_session_config_repo()
        self.ledger = ledger or get_ledger_repo()
        self.history_worker = history_worker or HistoryPersistWorker(self.history)
        self.ltm_worker = ltm_worker or LtmUpdateWorker(self.ltm)
        self.checkpoint_worker = checkpoint_worker or CheckpointPersistWorker(
            self.checkpoint
        )
        self._settings = get_settings()
        self.context = ContextManager(
            self.history,
            self.memory,
            self.ltm,
            checkpoint_repo=self.checkpoint,
            system_prompt=system_prompt,
            session_loader=self.get_session_config,
        )

    def ensure_ready(self) -> None:
        """Indexes + outbox workers (no graph / mem0 heavy init)."""
        self.history.ensure_ready()
        self.checkpoint.ensure_ready()
        self.resume_claims.ensure_ready()
        self.memory.ensure_ready()
        self.session_configs.ensure_ready()
        self.ledger.ensure_ready()
        self.history_worker.start()
        self.ltm_worker.start()
        self.checkpoint_worker.start()

    def list_history(
        self,
        session_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
        visible_only: bool = False,
        latest: bool = False,
    ) -> tuple[list, int]:
        sid = (session_id or "").strip()
        if not sid:
            return [], 0
        return self.history.list_session(
            sid,
            limit=limit,
            offset=offset,
            visible_only=visible_only,
            latest=latest,
        )

    def search_history(
        self,
        session_id: str,
        query: str,
        *,
        top_k: int = 5,
        visible_only: bool = False,
    ):
        sid = (session_id or "").strip()
        if not sid:
            return []
        return self.history.search_session(
            sid, query, top_k=top_k, visible_only=visible_only
        )

    def visible_message_count(self, session_id: str) -> int:
        _, total = self.list_history(session_id, limit=1, offset=0, visible_only=True)
        return int(total)

    def get_memory(self, target: str, *, session_id: str = "", user_id: str = "") -> str:
        return self.memory.read(session_id or "", target, user_id=user_id or "")

    def upsert_memory(
        self, target: str, content: str, *, session_id: str = "", user_id: str = ""
    ) -> str:
        self.memory.write(session_id or "", target, content, user_id=user_id or "")
        return self.memory.read(session_id or "", target, user_id=user_id or "")

    def voice_instructions(
        self,
        session_id: str,
        user_text: str = "",
        *,
        user_id: str = "",
        system_prompt: str | None = None,
        max_chars: int | None = None,
        include_roof: bool = False,
    ) -> str:
        return self.context.to_voice_instructions(
            session_id,
            user_text,
            user_id=user_id,
            system_prompt=system_prompt,
            max_chars=max_chars,
            include_roof=include_roof,
        )

    def invoke_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        session_id: str = "",
        user_id: str = "",
        approval_mode: ApprovalMode | str | None = None,
        turn_scope: Any | None = None,
    ) -> str:
        from harness.tools import invoke_tool

        return invoke_tool(
            name,
            arguments,
            session_id=session_id,
            user_id=user_id,
            approval_mode=approval_mode,
            turn_scope=turn_scope,
        )

    def commit_turn(
        self,
        session_id: str,
        *,
        user_id: str = "",
        user_text: str = "",
        assistant_text: str = "",
        tool_rows: list[dict[str, Any]] | None = None,
        messages: list[Any] | None = None,
        reply: str | None = None,
        turn_out: dict[str, Any] | None = None,
        interrupted: bool = False,
        extra_history_rows: list[HistoryRow] | None = None,
    ) -> str:
        """Persist history sync (+ async checkpoint/LTM). Return assistant turn_id."""
        sid = (session_id or "").strip()
        if not sid:
            return ""
        user_text = (user_text or "").strip()
        assistant_text = (assistant_text or "").strip()
        reply_text = (reply if reply is not None else assistant_text) or ""

        if messages is not None:
            rows = self.rows_from_turn(user_text, messages, reply_text)
        else:
            rows = self.rows_from_tool_trail(
                user_text,
                tool_rows,
                assistant_text,
                interrupted=interrupted,
            )
        if extra_history_rows:
            rows = list(rows) + list(extra_history_rows)

        turn_id = ""
        if rows:
            # Sync at response finish so final frame can include turn_id while
            # the client is already reading streamed tokens. Fall back to async
            # enqueue if the write fails so the turn response still completes.
            job = HistoryJob(session_id=sid, rows=rows, user_id=user_id or "")
            try:
                saved = self.history_worker.persist_sync(job, refresh=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "History sync failed session=%s; falling back to async: %s",
                    sid,
                    exc,
                )
                self.history_worker.enqueue(job)
                saved = []
            for msg in reversed(saved):
                if msg.role == "assistant":
                    turn_id = msg.turn_id
                    break
            if not turn_id and saved:
                turn_id = saved[-1].turn_id

        if turn_out is not None:
            snap = self.checkpoint_snapshot(
                sid,
                user_text,
                reply_text,
                turn_out,
                user_id=user_id,
                status=CheckpointStatus.COMPLETE,
            )
            self.checkpoint_worker.enqueue(
                CheckpointJob(session_id=sid, snapshot=snap)
            )

        if not interrupted and user_text and reply_text:
            cfg = self.get_session_config(sid)
            if cfg is None or cfg.ltm_enabled:
                self.enqueue_ltm(
                    sid,
                    user_id,
                    [
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": reply_text},
                    ],
                    interrupted=interrupted,
                )
        return turn_id

    def checkpoint_snapshot(
        self,
        session_id: str,
        user_text: str,
        reply: str,
        turn_out: dict[str, Any],
        *,
        user_id: str = "",
        approval_mode: str = "",
        status: str | CheckpointStatus = CheckpointStatus.COMPLETE,
        confirmation_id: str = "",
        pending: dict[str, Any] | None = None,
        messages_json: str = "",
    ) -> dict[str, Any]:
        """Build an OpenSearch checkpoint doc from AgentState-shaped turn_out."""
        try:
            turn_index = self.history.next_turn_index(session_id)
        except Exception:  # noqa: BLE001
            turn_index = 0
        state: AgentState = {
            **floors_of(turn_out),
            "session_id": session_id,
            "user_id": user_id or str(turn_out.get("user_id") or ""),
            "user_text": user_text,
            "reply": reply or "",
            "approval_mode": approval_mode
            or str(turn_out.get("approval_mode") or ""),
            "confirmation_id": confirmation_id
            or str(turn_out.get("confirmation_id") or ""),
            "pending": pending
            if pending is not None
            else (turn_out.get("pending") or {}),
            "mcp_tools": (
                turn_out["mcp_tools"]
                if isinstance(turn_out.get("mcp_tools"), dict)
                else {"*": [MCP_TOOLS_ALL]}
            ),
            "mcp_auth": bool(turn_out.get("mcp_auth")),
            "messages_json": messages_json
            or str(turn_out.get("messages_json") or ""),
            "was_compressed": bool(turn_out.get("was_compressed")),
            "turn_index": turn_index,
        }
        return checkpoint_doc(state, turn_index=turn_index, status=status)

    @staticmethod
    def rows_from_turn(
        user_text: str,
        messages: list[Any],
        reply: str,
    ) -> list[HistoryRow]:
        """Project ReAct messages into durable history rows (full tool bodies)."""
        rows: list[HistoryRow] = [HistoryRow(role="user", content=user_text)]
        saw_final_assistant = False
        for m in messages or []:
            if not isinstance(m, BaseMessage):
                continue
            if isinstance(m, HumanMessage):
                continue
            if isinstance(m, ToolMessage):
                from harness.tool_call_ids import normalize_tool_call_id

                content = m.content if isinstance(m.content, str) else str(m.content)
                rows.append(
                    HistoryRow(
                        role="tool",
                        content=content,
                        tool_name=getattr(m, "name", "") or "",
                        tool_call_id=normalize_tool_call_id(
                            getattr(m, "tool_call_id", "") or ""
                        ),
                    )
                )
                continue
            if isinstance(m, AIMessage):
                tool_calls = list(m.tool_calls or [])
                content = (
                    m.content if isinstance(m.content, str) else str(m.content or "")
                )
                if tool_calls:
                    from harness.tool_call_ids import normalize_tool_calls

                    serializable = []
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            serializable.append(tc)
                        else:
                            serializable.append(
                                {
                                    "id": getattr(tc, "id", "") or "",
                                    "name": getattr(tc, "name", "") or "",
                                    "args": getattr(tc, "args", {}) or {},
                                    "type": getattr(tc, "type", "tool_call")
                                    or "tool_call",
                                }
                            )
                    serializable = normalize_tool_calls(serializable)
                    rows.append(
                        HistoryRow(
                            role="assistant",
                            content=content or "",
                            tool_calls_json=json.dumps(
                                serializable, ensure_ascii=False
                            ),
                        )
                    )
                else:
                    text = (content or "").strip() or (reply or "")
                    if text:
                        rows.append(HistoryRow(role="assistant", content=text))
                        saw_final_assistant = True
        if not saw_final_assistant and (reply or "").strip():
            rows.append(HistoryRow(role="assistant", content=reply.strip()))
        return rows

    @staticmethod
    def rows_from_tool_trail(
        user_text: str,
        tool_rows: list[dict[str, Any]] | None,
        assistant_text: str,
        *,
        interrupted: bool,
    ) -> list[HistoryRow]:
        """Live / Realtime path: user + tool_calls + tool results + assistant.

        Emits the same pairing shape as ``rows_from_turn`` so ContextBuilder can
        rebuild a provider-legal transcript (assistant tool_calls → tool rows).
        """
        rows: list[HistoryRow] = []
        if user_text:
            rows.append(HistoryRow(role="user", content=user_text))
        if interrupted:
            return rows

        trail = list(tool_rows or [])
        if trail:
            serializable: list[dict[str, Any]] = []
            normalized: list[dict[str, Any]] = []
            for tr in trail:
                from harness.tool_call_ids import normalize_tool_call_id

                name = str(tr.get("name") or "")
                call_id = normalize_tool_call_id(
                    str(tr.get("call_id") or "").strip()
                ) or str(uuid.uuid4())
                args = tr.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except Exception:  # noqa: BLE001
                        args = {"_raw": args}
                if not isinstance(args, dict):
                    args = {}
                serializable.append(
                    {
                        "id": call_id,
                        "name": name,
                        "args": args,
                        "type": "tool_call",
                    }
                )
                normalized.append(
                    {
                        "name": name,
                        "call_id": call_id,
                        "content": str(tr.get("content") or tr.get("output") or ""),
                    }
                )
            rows.append(
                HistoryRow(
                    role="assistant",
                    content="",
                    tool_calls_json=json.dumps(serializable, ensure_ascii=False),
                )
            )
            for tr in normalized:
                rows.append(
                    HistoryRow(
                        role="tool",
                        content=tr["content"],
                        tool_name=tr["name"],
                        tool_call_id=tr["call_id"],
                    )
                )

        at = (assistant_text or "").strip()
        if at:
            rows.append(HistoryRow(role="assistant", content=at))
        return rows

    def enqueue_ltm(
        self,
        session_id: str,
        user_id: str,
        turn_messages: list[dict[str, str]],
        *,
        interrupted: bool,
    ) -> None:
        """Adds user & assistant(question & answer) messages to the long term memory"""
        _ = max(1, int(self._settings.ltm_every_n_turns))
        job = LtmJob(
            user_id=user_id,
            session_id=session_id,
            messages=list(turn_messages),
        )
        if interrupted:
            logger.info(
                "LTM enqueue after interrupted prior turn session=%s", session_id
            )
        self.ltm_worker.enqueue(job)


    def begin_confirmation(
        self,
        session_id: str,
        *,
        user_id: str,
        user_text: str,
        pending: PendingConfirmation,
        turn_out: dict[str, Any],
        messages: list[Any],
        approval_mode: ApprovalMode | str = ApprovalMode.CONFIRM,
    ) -> str:
        """Sync append awaiting_confirmation checkpoint (resume must not race outbox)."""
        from langchain_core.messages import messages_to_dict

        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        try:
            messages_json = json.dumps(
                messages_to_dict(list(messages or [])), ensure_ascii=False
            )
        except Exception:  # noqa: BLE001
            messages_json = "[]"
        snap = self.checkpoint_snapshot(
            sid,
            user_text,
            "",
            turn_out,
            user_id=user_id,
            approval_mode=str(approval_mode),
            status=CheckpointStatus.AWAITING_CONFIRMATION,
            confirmation_id=pending.confirmation_id,
            pending=pending.to_dict(),
            messages_json=messages_json,
        )
        # refresh so Nest can approve as soon as paused is emitted
        return self.checkpoint.append(sid, snap, refresh=True)

    def supersede_if_pending(self, session_id: str) -> bool:
        """If latest is awaiting_confirmation or running, mark superseded. Returns True if did."""
        sid = (session_id or "").strip()
        if not sid:
            return False
        latest = self.checkpoint.get_latest(sid)
        status = str((latest or {}).get("status") or "")
        if not latest or status not in {
            str(CheckpointStatus.AWAITING_CONFIRMATION),
            str(CheckpointStatus.RUNNING),
        }:
            return False
        snap = dict(latest)
        snap["status"] = str(CheckpointStatus.SUPERSEDED)
        self.checkpoint.append(sid, snap, refresh=True)
        return True

    def append_running_checkpoint(
        self,
        session_id: str,
        *,
        user_id: str,
        user_text: str,
        turn_out: dict[str, Any],
        messages: list[Any],
        approval_mode: ApprovalMode | str = ApprovalMode.CONFIRM,
        tool_rounds: int = 0,
    ) -> dict[str, Any]:
        """Sync append a mid-turn ``running`` checkpoint; return stream payload."""
        from langchain_core.messages import messages_to_dict

        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")
        try:
            messages_json = json.dumps(
                messages_to_dict(list(messages or [])), ensure_ascii=False
            )
        except Exception:  # noqa: BLE001
            messages_json = "[]"
        snap = self.checkpoint_snapshot(
            sid,
            user_text,
            "",
            turn_out,
            user_id=user_id,
            approval_mode=str(approval_mode),
            status=CheckpointStatus.RUNNING,
            messages_json=messages_json,
        )
        snap["tool_rounds"] = int(tool_rounds or 0)
        doc_id = self.checkpoint.append(sid, snap, refresh=True)
        return {
            "checkpoint_id": str(snap.get("checkpoint_id") or doc_id),
            "session_id": sid,
            "status": str(CheckpointStatus.RUNNING),
            "tool_rounds": int(tool_rounds or 0),
        }

    def get_confirmation_checkpoint(
        self, session_id: str, confirmation_id: str
    ) -> dict[str, Any] | None:
        """Latest checkpoint for this confirmation_id (any status)."""
        return self.checkpoint.get_latest_for_confirmation(
            session_id, confirmation_id
        )

    def get_pending_confirmation(
        self, session_id: str, confirmation_id: str
    ) -> tuple[dict[str, Any], PendingConfirmation] | None:
        """Session-latest awaiting checkpoint matching confirmation_id."""
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        if not sid or not cid:
            return None
        latest = self.checkpoint.get_latest(sid)
        if not latest or (latest.get("status") or "") != str(
            CheckpointStatus.AWAITING_CONFIRMATION
        ):
            return None
        if str(latest.get("confirmation_id") or "") != cid:
            return None
        pending = PendingConfirmation.from_dict(latest.get("pending") or {})
        if pending is None or not pending.tool_name:
            return None
        return latest, pending

    def resolve_awaiting_confirmation(
        self, session_id: str, confirmation_id: str
    ) -> tuple[dict[str, Any], PendingConfirmation] | None:
        """Single lookup for a resumable awaiting confirmation.

        Prefers the checkpoint for this confirmation_id when it is still
        awaiting; falls back to session-latest awaiting with the same cid
        (covers index lag between the two queries).
        """
        sid = (session_id or "").strip()
        cid = (confirmation_id or "").strip()
        if not sid or not cid:
            return None
        snap = self.get_confirmation_checkpoint(sid, cid)
        if snap and str(snap.get("status") or "") == str(
            CheckpointStatus.AWAITING_CONFIRMATION
        ):
            pending = PendingConfirmation.from_dict(snap.get("pending") or {})
            if pending is not None and pending.tool_name:
                return snap, pending
        return self.get_pending_confirmation(sid, cid)

    def try_claim_resume(self, confirmation_id: str, session_id: str) -> bool:
        claim = ResumeClaim.create(
            confirmation_id=confirmation_id, session_id=session_id
        )
        return bool(self.resume_claims.try_claim(claim))

    def get_resume_claim(self, confirmation_id: str) -> ResumeClaim | None:
        raw = self.resume_claims.get(confirmation_id)
        if raw is None:
            return None
        if isinstance(raw, ResumeClaim):
            return raw
        return ResumeClaim.from_dict(raw if isinstance(raw, dict) else None)

    def try_begin_turn_claim(self, claim: Any) -> bool:
        """Create-only turn idempotency claim. True if this caller owns the turn."""
        from harness.idempotency import TurnIdempotencyClaim, turn_claim_id

        if not isinstance(claim, TurnIdempotencyClaim):
            claim = TurnIdempotencyClaim.from_dict(claim)  # type: ignore[arg-type]
        if claim is None:
            raise ValueError("turn claim required")
        doc_id = turn_claim_id(claim.session_id, claim.idempotency_key)
        return bool(self.resume_claims.try_create_doc(doc_id, claim.to_dict()))

    def get_turn_claim(self, session_id: str, key: str) -> Any | None:
        from harness.idempotency import TurnIdempotencyClaim, turn_claim_id

        doc_id = turn_claim_id(session_id, key)
        raw = self.resume_claims.get_doc(doc_id)
        return TurnIdempotencyClaim.from_dict(raw)

    def complete_turn_claim(
        self,
        session_id: str,
        key: str,
        *,
        request_hash: str,
        response: dict[str, Any],
        existing: Any | None = None,
    ) -> None:
        from datetime import datetime, timezone

        from harness.idempotency import TurnIdempotencyClaim, turn_claim_id

        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        base = existing
        if base is None:
            base = self.get_turn_claim(session_id, key)
        if isinstance(base, TurnIdempotencyClaim):
            claim = base
        else:
            claim = TurnIdempotencyClaim.begin(
                session_id=session_id, key=key, request_hash=request_hash
            )
        claim.status = "complete"
        claim.request_hash = (request_hash or claim.request_hash or "").strip()
        claim.updated_at = now
        claim.response = dict(response or {})
        if not claim.created_at:
            claim.created_at = now
        doc_id = turn_claim_id(session_id, key)
        self.resume_claims.put_doc(doc_id, claim.to_dict(), refresh=False)

    def refresh_turn_claim_in_flight(
        self, session_id: str, key: str, *, request_hash: str
    ) -> Any:
        """Overwrite an expired in_flight claim so a retry may re-run."""
        from harness.idempotency import TurnIdempotencyClaim, turn_claim_id

        claim = TurnIdempotencyClaim.begin(
            session_id=session_id, key=key, request_hash=request_hash
        )
        doc_id = turn_claim_id(session_id, key)
        self.resume_claims.put_doc(doc_id, claim.to_dict(), refresh=True)
        return claim


    def resolve_confirmation_checkpoint(
        self,
        session_id: str,
        *,
        base: dict[str, Any],
        status: str | CheckpointStatus,
        reply: str = "",
        turn_out: dict[str, Any] | None = None,
    ) -> None:
        """Sync append so resume replay does not race the checkpoint outbox."""
        snap = self.checkpoint_snapshot(
            session_id,
            str(base.get("user_text") or ""),
            reply,
            turn_out or base,
            user_id=str(base.get("user_id") or ""),
            approval_mode=str(base.get("approval_mode") or ""),
            status=status,
            confirmation_id=str(base.get("confirmation_id") or ""),
            pending={},
            messages_json=str(
                (turn_out or {}).get("messages_json")
                or base.get("messages_json")
                or ""
            ),
        )
        self.checkpoint.append(session_id, snap, refresh=True)


    def get_session_state(self, session_id: str) -> dict[str, Any] | None:
        """Recoverable session runtime state (pending HITL, etc.).

        Returns None if the session config does not exist.
        ``pending`` is set only while latest checkpoint is awaiting_confirmation
        and parses through PendingConfirmation (same rules as resume).
        """
        sid = (session_id or "").strip()
        if not sid:
            return None
        cfg = self.get_session_config(sid)
        if cfg is None:
            return None
        latest = self.checkpoint.get_latest(sid)
        if not latest:
            return {
                "session_id": sid,
                "status": "idle",
                "confirmation_id": "",
                "pending": None,
            }
        status = str(latest.get("status") or CheckpointStatus.COMPLETE)
        cid = ""
        pending = None
        if status == str(CheckpointStatus.AWAITING_CONFIRMATION):
            cid = str(latest.get("confirmation_id") or "")
            pc = PendingConfirmation.from_dict(latest.get("pending") or {})
            if pc is not None:
                pending = pc.to_dict()
                if not cid:
                    cid = pc.confirmation_id
        return {
            "session_id": sid,
            "status": status,
            "confirmation_id": cid,
            "pending": pending,
        }

    def get_session_config(self, session_id: str) -> SessionConfig | None:
        return self.session_configs.get(session_id)

    def create_session(
        self,
        *,
        session_id: str,
        system_prompt: str,
        mcp_servers: dict[str, str] | None = None,
        bound_mcp_tools: dict[str, list[str]] | None = None,
        max_messages: int = MAX_VISIBLE_MESSAGES,
        memory_enabled: bool = True,
        ltm_enabled: bool = True,
        compress_prompt: str = "",
        compress: CompressTemplates | Mapping[str, Any] | None = None,
        middle_n: int = 0,
        context_window_budget: int = 0,
        mid_turn_checkpoint_every_n: int = 3,
        mid_turn_checkpoint_min_interval_s: float = 60.0,
        bridges: BridgesConfig | Mapping[str, Any] | None = None,
        hooks_enabled: bool = True,
        max_llm_calls: int = 0,
        overwrite: bool = False,
    ) -> SessionConfig:
        """Bootstrap a session: F0 system_prompt + MCP server name→URL map."""
        return self.session_configs.create(
            session_id=session_id,
            system_prompt=system_prompt,
            mcp_servers=mcp_servers,
            bound_mcp_tools=bound_mcp_tools,
            max_messages=max_messages,
            memory_enabled=memory_enabled,
            ltm_enabled=ltm_enabled,
            compress_prompt=compress_prompt,
            compress=compress,
            middle_n=middle_n,
            context_window_budget=context_window_budget,
            mid_turn_checkpoint_every_n=mid_turn_checkpoint_every_n,
            mid_turn_checkpoint_min_interval_s=mid_turn_checkpoint_min_interval_s,
            bridges=bridges,
            hooks_enabled=hooks_enabled,
            max_llm_calls=max_llm_calls,
            overwrite=overwrite,
        )



    def list_files(
        self, session_id: str, *, include_pending_delete: bool = False
    ) -> list[dict[str, Any]]:
        sid = normalize_session_id(session_id)
        doc = self.ledger.get(sid)
        out: list[dict[str, Any]] = []
        for fid, meta in sorted(doc.files.items(), key=lambda kv: kv[0]):
            if not include_pending_delete and meta.status != "active":
                continue
            item = meta.model_dump()
            item["file_id"] = fid
            out.append(item)
        return out



    def delete_file(self, session_id: str, file_id: str, *, soft: bool = True) -> bool:
        """Drop or soft-delete ledger file metadata only (no blob store)."""
        sid = normalize_session_id(session_id)
        fid = (file_id or "").strip()
        doc = self.ledger.get(sid)
        if fid not in doc.files:
            return False
        if soft:
            self.ledger.set_file_status(sid, fid, "pending_delete")
            return True
        self.ledger.remove_file(sid, fid)
        return True

    def delete_session(self, session_id: str) -> dict[str, int]:
        """Remove session-scoped OpenSearch data: history, config, checkpoints.

        Does not delete cross-session USER.md / AGENT.md or mem0 LTM.
        Ledger precision entries are left in place; file metadata stubs are cleared.
        """
        # TODO: make this soft delete & enqueue job for it
        sid = normalize_session_id(session_id)
        if not sid:
            raise ValueError("session_id required")
        history_deleted = int(self.history.delete_session(sid) or 0)
        config_deleted = int(self.session_configs.delete(sid) or 0)
        checkpoint_deleted = int(self.checkpoint.delete_session(sid) or 0)
        files_deleted = 0
        # drop file metadata stubs; keep precision entries
        try:
            doc = self.ledger.get(sid)
            for fid in list(doc.files.keys()):
                if self.ledger.remove_file(sid, fid):
                    files_deleted += 1
        except Exception:  # noqa: BLE001
            logger.exception("ledger file pointer cleanup failed session=%s", sid)
        return {
            "history": history_deleted,
            "config": config_deleted,
            "checkpoints": checkpoint_deleted,
            "files": files_deleted,
        }

    def get_mcp_servers(self, session_id: str) -> dict[str, str]:
        cfg = self.get_session_config(session_id)
        return dict(cfg.mcp_servers) if cfg else {}

    def get_system_prompt(self, session_id: str) -> str | None:
        cfg = self.get_session_config(session_id)
        if cfg is None:
            return None
        text = (cfg.system_prompt or "").strip()
        return text or None



_session: HarnessSession | None = None


def get_harness_session() -> HarnessSession:
    global _session
    if _session is None:
        _session = HarnessSession()
    return _session
