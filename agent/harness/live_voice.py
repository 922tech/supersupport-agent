"""Live WebRTC (OpenAI Realtime) owned by the harness.

Separate from /v1/turn (PTT + LangGraph + sentence TTS).
Realtime decides tools/speech; harness supplies context, runs tools, outboxes history.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import httpx

from harness.clients import get_checkpoint_repo, get_history_repo, get_ltm_repo, get_memory_repo
from harness.config import Settings, get_settings
from harness.context import ContextManager
from harness.history_worker import HistoryJob, HistoryPersistWorker, HistoryRow
from harness.runtime import current_session_id, current_user_id
from harness.tool_api import invoke_tool, list_openai_tools

logger = logging.getLogger(__name__)

LIVE_BASE_INSTRUCTIONS = """You are SuperSupport, a voice support agent for ClientServe.ai.
Speak in short, natural sentences. Be calm, warm, and plainspoken.
Use tools for product facts, memory, and session history — do not invent pricing or SLAs.
When no tool is needed, answer with voice only.
Save durable user facts with memory_edit target=user; session notes with target=agent.
For intro/discovery calls use list_mcp_tools then call_mcp_tool on server "intro-calls".
"""


def _normalize_sdp(sdp: str) -> str:
    body = (sdp or "").replace("\r\n", "\n").replace("\n", "\r\n").strip()
    return body + "\r\n"


def _truncate(text: str, max_chars: int) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1].rstrip() + "…"


class LiveVoiceService:
    """OpenAI Realtime session minting + tools + history outbox for live V2V."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        history_worker: HistoryPersistWorker | None = None,
        context: ContextManager | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        history = get_history_repo()
        self._history_worker = history_worker or HistoryPersistWorker(history)
        self._context = context or ContextManager(
            history,
            get_memory_repo(),
            get_ltm_repo(),
            checkpoint_repo=get_checkpoint_repo(),
        )

    def ensure_ready(self) -> None:
        self._history_worker.start()

    def _api_key(self) -> str:
        key = (self._settings.openai_api_token or "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_TOKEN is not configured on harness")
        return key

    def _model(self) -> str:
        return (self._settings.openai_realtime_model or "gpt-realtime-2.1-mini").strip()

    def _voice(self) -> str:
        return (self._settings.openai_realtime_voice or "alloy").strip()

    def _http(self) -> httpx.Client:
        return httpx.Client(
            proxy=self._settings.http_proxy or None,
            timeout=120.0,
        )

    def build_instructions(self, session_id: str, user_id: str) -> str:
        """ContextManager snapshot as text for Realtime (cheap vs audio)."""
        sid = (session_id or "").strip()
        uid = (user_id or self._settings.ltm_user_id or "").strip()
        tok_s = current_session_id.set(sid)
        tok_u = current_user_id.set(uid)
        try:
            ctx = self._context.build(sid or "live", "")
        except Exception:  # noqa: BLE001
            logger.exception("live context build failed; using base instructions")
            ctx = {}
        finally:
            current_user_id.reset(tok_u)
            current_session_id.reset(tok_s)

        parts = [LIVE_BASE_INSTRUCTIONS.strip(), "", "Session context (read-only; use tools to change memory):"]
        user_md = (ctx.get("user_md") or "").strip()
        agent_md = (ctx.get("agent_md") or "").strip()
        parts.append("[USER.md]\n" + (user_md or "(empty)"))
        parts.append("[AGENT.md]\n" + (agent_md or "(empty)"))
        ltm = (ctx.get("ltm") or "").strip()
        if ltm:
            parts.append("[Long-term memory]\n" + _truncate(ltm, 1500))
        compressed = (ctx.get("compressed") or "").strip()
        if compressed:
            parts.append("[Compressed middle]\n" + _truncate(compressed, 1200))
        # Keep instructions bounded for Realtime.
        text = "\n\n".join(parts)
        return _truncate(text, 12000)

    def _session_config(self, instructions: str) -> dict[str, Any]:
        return {
            "type": "realtime",
            "model": self._model(),
            "instructions": instructions,
            "tools": list_openai_tools(),
            "tool_choice": "auto",
            "audio": {
                "input": {"transcription": {"model": "gpt-4o-mini-transcribe"}},
                "output": {"voice": self._voice()},
            },
        }

    def _client_secret(self, session_cfg: dict[str, Any], safety_id: str) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
            "OpenAI-Safety-Identifier": safety_id,
        }
        with self._http() as client:
            res = client.post(
                "https://api.openai.com/v1/realtime/client_secrets",
                headers=headers,
                json={"session": session_cfg},
            )
            text = res.text
            if res.status_code >= 400:
                logger.error("client_secrets %s: %s", res.status_code, text[:400])
                raise RuntimeError(
                    f"OpenAI client_secrets failed ({res.status_code}): {text[:240]}"
                )
            data = res.json()
        secret = (data.get("value") or "").strip()
        if not secret:
            raise RuntimeError("OpenAI client_secrets returned no value")
        return secret

    def create_webrtc_session(
        self,
        sdp_offer: str,
        *,
        session_id: str = "",
        user_id: str = "",
    ) -> str:
        """Exchange browser SDP for Realtime answer; inject harness context."""
        sdp = _normalize_sdp(sdp_offer)
        if not sdp.startswith("v="):
            raise ValueError("Invalid SDP offer")

        uid = (user_id or "").strip()
        sid = (session_id or "").strip()
        instructions = self.build_instructions(sid, uid)
        session_cfg = self._session_config(instructions)
        safety = hashlib.sha256(f"supersupport:{uid or 'anon'}".encode()).hexdigest()[:32]
        ephemeral = self._client_secret(session_cfg, safety)

        logger.info(
            "live WebRTC call model=%s tools=%d sdpBytes=%d session=%s",
            self._model(),
            len(session_cfg["tools"]),
            len(sdp),
            sid or "-",
        )
        headers = {
            "Authorization": f"Bearer {ephemeral}",
            "Content-Type": "application/sdp",
            "Accept": "application/sdp",
        }
        with self._http() as client:
            res = client.post(
                "https://api.openai.com/v1/realtime/calls",
                headers=headers,
                content=sdp.encode("utf-8"),
            )
            answer = res.text
            if res.status_code >= 400:
                logger.error("realtime calls %s: %s", res.status_code, answer[:500])
                raise RuntimeError(
                    f"OpenAI Realtime session failed ({res.status_code}): {answer[:300]}"
                )
        if not answer.strip().startswith("v="):
            raise RuntimeError("OpenAI Realtime returned a non-SDP answer")
        return answer

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        *,
        session_id: str = "",
        user_id: str = "",
    ) -> str:
        return invoke_tool(
            name,
            arguments or {},
            session_id=session_id,
            user_id=user_id,
        )

    def commit_turn(
        self,
        *,
        session_id: str,
        user_text: str = "",
        assistant_text: str = "",
        tool_rows: list[dict[str, Any]] | None = None,
        interrupted: bool = False,
    ) -> dict[str, Any]:
        """Outbox a finished (or interrupted) live turn to history."""
        sid = (session_id or "").strip()
        if not sid:
            raise ValueError("session_id required")

        if interrupted:
            # Only keep the user utterance if present; skip incomplete assistant.
            rows: list[HistoryRow] = []
            ut = (user_text or "").strip()
            if ut:
                rows.append(HistoryRow(role="user", content=ut))
            if rows:
                self._history_worker.enqueue(HistoryJob(session_id=sid, rows=rows))
            return {"ok": True, "committed": len(rows), "interrupted": True}

        rows = []
        ut = (user_text or "").strip()
        if ut:
            rows.append(HistoryRow(role="user", content=ut))
        for tr in tool_rows or []:
            content = str(tr.get("content") or tr.get("output") or "")
            rows.append(
                HistoryRow(
                    role="tool",
                    content=content,
                    tool_name=str(tr.get("name") or tr.get("tool_name") or ""),
                    tool_call_id=str(tr.get("call_id") or tr.get("tool_call_id") or ""),
                )
            )
        at = (assistant_text or "").strip()
        if at:
            rows.append(HistoryRow(role="assistant", content=at))
        if not rows:
            return {"ok": True, "committed": 0, "interrupted": False}

        self._history_worker.enqueue(HistoryJob(session_id=sid, rows=rows))
        return {"ok": True, "committed": len(rows), "interrupted": False}


_live: LiveVoiceService | None = None


def get_live_voice_service() -> LiveVoiceService:
    global _live
    if _live is None:
        # Share history outbox with TurnService when available.
        from harness.turn import get_turn_service

        ts = get_turn_service()
        _live = LiveVoiceService(history_worker=ts._history_worker)
    return _live
