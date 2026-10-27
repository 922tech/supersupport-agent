"""LiveKit SuperSupport voice agent — reuses harness tools/context/history."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

load_dotenv(_ROOT / ".env")
os.environ.setdefault("MEM0_TELEMETRY", "false")
if os.environ.get("OPENAI_API_TOKEN") and not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.environ["OPENAI_API_TOKEN"]
# LiveKit agent WS must not go through HTTP_PROXY (aiohttp ignores NO_PROXY when proxy= is set)
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)

from livekit.agents import (  # noqa: E402
    Agent,
    AgentSession,
    AgentServer,
    JobContext,
    RunContext,
    cli,
    function_tool,
    room_io,
)
from livekit.plugins import openai  # noqa: E402

from harness.clients import (  # noqa: E402
    get_checkpoint_repo,
    get_history_repo,
    get_ltm_repo,
    get_memory_repo,
)
from harness.config import get_settings  # noqa: E402
from harness.context import ContextManager  # noqa: E402
from harness.history_worker import HistoryJob, HistoryPersistWorker, HistoryRow  # noqa: E402
from harness.ltm_worker import LtmJob, LtmUpdateWorker  # noqa: E402
from harness.runtime import current_session_id, current_user_id  # noqa: E402
from harness.tool_api import invoke_tool, list_openai_tools  # noqa: E402

logger = logging.getLogger("supersupport.livekit")

LIVE_INSTRUCTIONS = """You are SuperSupport, a voice support agent for ClientServe.ai.
Speak in short, natural sentences. Be calm, warm, and plainspoken.
Use tools for product facts, memory, and session history — do not invent pricing or SLAs.
When no tool is needed, answer with voice only.
Save durable user facts with memory_edit target=user; session notes with target=agent.
For intro/discovery calls use list_mcp_tools then call_mcp_tool on server "intro-calls".
"""

AGENT_NAME = os.getenv("LIVEKIT_AGENT_NAME", "supersupport")


def _session_userdata(session: AgentSession | None) -> dict[str, Any]:
    if session is None:
        return {}
    ud = session.userdata
    if not isinstance(ud, dict):
        ud = {}
        session.userdata = ud
    return ud


def _make_livekit_tools() -> list:
    """Wrap harness OpenAI-style tools as LiveKit raw function_tools."""
    tools_out = []
    for spec in list_openai_tools():
        name = spec["name"]
        description = spec.get("description") or name
        parameters = spec.get("parameters") or {"type": "object", "properties": {}}

        def _factory(tool_name: str, tool_desc: str, tool_params: dict):
            async def _impl(
                raw_arguments: dict[str, object],
                context: RunContext,
            ) -> str:
                ud = _session_userdata(context.session)
                sid = str(ud.get("session_id") or "")
                uid = str(ud.get("user_id") or "")
                trail = ud.setdefault("_tool_trail", [])
                if not isinstance(trail, list):
                    trail = []
                    ud["_tool_trail"] = trail
                args = raw_arguments if isinstance(raw_arguments, dict) else {}
                try:
                    out = invoke_tool(
                        tool_name,
                        {k: v for k, v in args.items()},
                        session_id=sid,
                        user_id=uid,
                    )
                except Exception as exc:  # noqa: BLE001
                    out = json.dumps({"ok": False, "error": str(exc)})
                text = out if isinstance(out, str) else json.dumps(out)
                trail.append({"name": tool_name, "call_id": "", "content": text})
                return text

            _impl.__name__ = tool_name
            _impl.__doc__ = tool_desc
            return function_tool(
                _impl,
                raw_schema={
                    "name": tool_name,
                    "description": tool_desc,
                    "parameters": tool_params,
                },
            )

        tools_out.append(_factory(name, description, parameters))
    return tools_out


class SuperSupportAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=LIVE_INSTRUCTIONS,
            tools=_make_livekit_tools(),
        )
        history = get_history_repo()
        self._history_worker = HistoryPersistWorker(history)
        self._ltm_worker = LtmUpdateWorker(get_ltm_repo())
        self._context = ContextManager(
            history,
            get_memory_repo(),
            get_ltm_repo(),
            checkpoint_repo=get_checkpoint_repo(),
        )
        self._history_worker.start()
        self._ltm_worker.start()
        self._turn_user = ""
        self._interrupted = False
        self._committed_for_turn = False

    def _ids(self) -> tuple[str, str]:
        ud = _session_userdata(self.session)
        return str(ud.get("session_id") or ""), str(ud.get("user_id") or "")

    def _context_block(self) -> str:
        sid, uid = self._ids()
        tok_s = current_session_id.set(sid)
        tok_u = current_user_id.set(uid)
        try:
            ctx = self._context.build(sid or "live", self._turn_user or "")
        except Exception:  # noqa: BLE001
            logger.exception("context build failed")
            return ""
        finally:
            current_user_id.reset(tok_u)
            current_session_id.reset(tok_s)
        parts = []
        user_md = (ctx.get("user_md") or "").strip()
        agent_md = (ctx.get("agent_md") or "").strip()
        parts.append("[USER.md]\n" + (user_md or "(empty)"))
        parts.append("[AGENT.md]\n" + (agent_md or "(empty)"))
        ltm = (ctx.get("ltm") or "").strip()
        if ltm:
            parts.append("[Long-term memory]\n" + ltm[:1500])
        compressed = (ctx.get("compressed") or "").strip()
        if compressed:
            parts.append("[Compressed middle]\n" + compressed[:1200])
        return "\n\n".join(parts)

    async def on_enter(self) -> None:
        block = self._context_block()
        if block:
            await self.update_instructions(
                LIVE_INSTRUCTIONS + "\n\nSession context:\n" + block
            )
        await self.session.generate_reply(
            instructions="Greet briefly and offer to help with ClientServe.ai support."
        )

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:  # noqa: ANN001
        text = ""
        if new_message is not None:
            text = getattr(new_message, "text_content", None) or ""
            if callable(text):
                text = text() or ""
            if not text and getattr(new_message, "content", None):
                c = new_message.content
                if isinstance(c, str):
                    text = c
                elif isinstance(c, list):
                    bits = []
                    for x in c:
                        bits.append(getattr(x, "text", None) or str(x))
                    text = " ".join(bits)
        self._turn_user = (text or "").strip()
        self._interrupted = False
        self._committed_for_turn = False
        ud = _session_userdata(self.session)
        ud["_tool_trail"] = []

        block = self._context_block()
        if block:
            await self.update_instructions(
                LIVE_INSTRUCTIONS + "\n\nSession context:\n" + block
            )

    def commit_history(self, assistant_text: str, *, interrupted: bool) -> None:
        if self._committed_for_turn and not interrupted:
            return
        sid, uid = self._ids()
        if not sid:
            return
        ud = _session_userdata(self.session)
        trail = ud.get("_tool_trail") or []
        rows: list[HistoryRow] = []
        if self._turn_user:
            rows.append(HistoryRow(role="user", content=self._turn_user))
        if not interrupted:
            for tr in trail:
                rows.append(
                    HistoryRow(
                        role="tool",
                        content=str(tr.get("content") or ""),
                        tool_name=str(tr.get("name") or ""),
                        tool_call_id=str(tr.get("call_id") or ""),
                    )
                )
            at = (assistant_text or "").strip()
            if at:
                rows.append(HistoryRow(role="assistant", content=at))
        elif self._turn_user:
            # interrupt: user-only row already queued above
            pass
        if rows:
            self._history_worker.enqueue(HistoryJob(session_id=sid, rows=rows))
        if not interrupted and self._turn_user and assistant_text:
            self._ltm_worker.enqueue(
                LtmJob(
                    user_id=uid or get_settings().ltm_user_id,
                    session_id=sid,
                    messages=[
                        {"role": "user", "content": self._turn_user},
                        {"role": "assistant", "content": assistant_text},
                    ],
                )
            )
        self._committed_for_turn = True
        self._turn_user = ""
        ud["_tool_trail"] = []


def _parse_room_meta(ctx: JobContext) -> dict[str, Any]:
    """session_id / user_id from room name + participant attributes / metadata."""
    room = ctx.room
    sid = (room.name or "").strip()
    uid = ""
    for p in room.remote_participants.values():
        attrs = getattr(p, "attributes", None) or {}
        if isinstance(attrs, dict):
            uid = str(attrs.get("user_id") or attrs.get("userId") or uid)
            if attrs.get("session_id") or attrs.get("sessionId"):
                sid = str(attrs.get("session_id") or attrs.get("sessionId"))
        meta = getattr(p, "metadata", None) or ""
        if meta and isinstance(meta, str) and meta.strip().startswith("{"):
            try:
                data = json.loads(meta)
                sid = str(data.get("session_id") or sid)
                uid = str(data.get("user_id") or uid)
            except Exception:  # noqa: BLE001
                pass
        if uid:
            break
    meta = getattr(room, "metadata", None) or ""
    if meta and isinstance(meta, str) and meta.strip().startswith("{"):
        try:
            data = json.loads(meta)
            sid = str(data.get("session_id") or sid)
            uid = str(data.get("user_id") or uid)
        except Exception:  # noqa: BLE001
            pass
    # Job metadata from agent dispatch
    job_meta = getattr(getattr(ctx, "job", None), "metadata", None) or ""
    if job_meta and isinstance(job_meta, str) and job_meta.strip().startswith("{"):
        try:
            data = json.loads(job_meta)
            sid = str(data.get("session_id") or sid)
            uid = str(data.get("user_id") or uid)
        except Exception:  # noqa: BLE001
            pass
    return {"session_id": sid, "user_id": uid, "_tool_trail": []}


server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    userdata = _parse_room_meta(ctx)
    logger.info(
        "livekit session start room=%s session_id=%s user_id=%s",
        ctx.room.name,
        userdata.get("session_id"),
        userdata.get("user_id"),
    )

    # True live path: OpenAI Realtime S2S (tools still on the Agent).
    # Browser <-> LiveKit WebRTC <-> this worker <-> OpenAI Realtime (WS), not
    # browser-direct OpenAI Realtime WebRTC.
    session = AgentSession(
        userdata=userdata,
        llm=openai.realtime.RealtimeModel(
            model=os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime"),
            voice=os.getenv("OPENAI_REALTIME_VOICE", "alloy"),
            api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_TOKEN"),
        ),
    )

    agent = SuperSupportAgent()

    @session.on("conversation_item_added")
    def _on_item(ev) -> None:  # noqa: ANN001
        item = getattr(ev, "item", None)
        if item is None:
            return
        role = str(getattr(item, "role", None) or "")
        if role != "assistant":
            return
        text = getattr(item, "text_content", None) or ""
        if callable(text):
            text = text() or ""
        if not text and getattr(item, "content", None):
            text = str(item.content)
        if text and not agent._interrupted:
            agent.commit_history(str(text), interrupted=False)

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:  # noqa: ANN001
        old = str(getattr(ev, "old_state", None) or "")
        new = str(getattr(ev, "new_state", None) or "")
        # speaking -> listening without a commit often means barge-in
        if old == "speaking" and new == "listening" and agent._turn_user:
            agent._interrupted = True

    @session.on("close")
    def _on_close(ev) -> None:  # noqa: ANN001
        if agent._turn_user and not agent._committed_for_turn:
            agent.commit_history("", interrupted=True)

    await session.start(
        room=ctx.room,
        agent=agent,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
