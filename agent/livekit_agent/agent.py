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

from harness.session import HarnessSession, get_harness_session  # noqa: E402
from harness.tool_api import list_openai_tools  # noqa: E402
from harness.turn_scope import make_turn_scope  # noqa: E402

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
                mode = str(ud.get("approval_mode") or "")
                trail = ud.setdefault("_tool_trail", [])
                if not isinstance(trail, list):
                    trail = []
                    ud["_tool_trail"] = trail
                args = raw_arguments if isinstance(raw_arguments, dict) else {}
                try:
                    out = get_harness_session().invoke_tool(
                        tool_name,
                        {k: v for k, v in args.items()},
                        session_id=sid,
                        user_id=uid,
                        approval_mode=mode or None,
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
    def __init__(self, session: HarnessSession | None = None) -> None:
        super().__init__(
            instructions=LIVE_INSTRUCTIONS,
            tools=_make_livekit_tools(),
        )
        self._session = session or get_harness_session()
        self._session.ensure_ready()
        self._turn_user = ""
        self._interrupted = False
        self._committed_for_turn = False

    def _ids(self) -> tuple[str, str]:
        ud = _session_userdata(self.session)
        return str(ud.get("session_id") or ""), str(ud.get("user_id") or "")

    def _turn_scope(self):
        sid, uid = self._ids()
        ud = _session_userdata(self.session)
        mode = str(ud.get("approval_mode") or "")
        return make_turn_scope(
            session_id=sid or "live",
            user_id=uid,
            approval_mode=mode or None,
        )

    def _voice_instructions(self) -> str:
        """Same floors as /v1/turn, flattened for Realtime instructions."""
        try:
            scope = self._turn_scope()
            return self._session.voice_instructions(
                scope.session_id or "live",
                self._turn_user or "",
                user_id=scope.user_id,
                system_prompt=LIVE_INSTRUCTIONS,
                include_roof=False,
            )
        except Exception:  # noqa: BLE001
            logger.exception("context build failed")
            return LIVE_INSTRUCTIONS

    async def on_enter(self) -> None:
        await self.update_instructions(self._voice_instructions())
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

        await self.update_instructions(self._voice_instructions())

    def on_assistant_item(self, text: str) -> None:
        """LiveKit conversation_item_added (assistant) → persist finished turn."""
        if self._interrupted:
            return
        body = (text or "").strip()
        if not body:
            return
        self._commit_history(body, interrupted=False)

    def on_barge_in(self) -> None:
        """speaking → listening while a user turn is open → treat as interrupt."""
        if self._turn_user:
            self._interrupted = True

    def on_session_close(self) -> None:
        """Flush user-only history if the session ends mid-turn."""
        if self._turn_user and not self._committed_for_turn:
            self._commit_history("", interrupted=True)

    def _commit_history(self, assistant_text: str, *, interrupted: bool) -> None:
        if self._committed_for_turn and not interrupted:
            return
        sid, uid = self._ids()
        if not sid:
            return
        ud = _session_userdata(self.session)
        trail = ud.get("_tool_trail") or []
        self._session.commit_turn(
            sid,
            user_id=uid,
            user_text=self._turn_user,
            assistant_text=assistant_text or "",
            tool_rows=list(trail) if isinstance(trail, list) else [],
            interrupted=interrupted,
        )
        self._committed_for_turn = True
        self._turn_user = ""
        ud["_tool_trail"] = []


def _parse_room_meta(ctx: JobContext) -> dict[str, Any]:
    """session_id / user_id from room name + participant attributes / metadata."""
    room = ctx.room
    sid = (room.name or "").strip()
    uid = ""
    mode = ""
    for p in room.remote_participants.values():
        attrs = getattr(p, "attributes", None) or {}
        if isinstance(attrs, dict):
            uid = str(attrs.get("user_id") or attrs.get("userId") or uid)
            mode = str(attrs.get("approval_mode") or attrs.get("approvalMode") or mode)
            if attrs.get("session_id") or attrs.get("sessionId"):
                sid = str(attrs.get("session_id") or attrs.get("sessionId"))
        meta = getattr(p, "metadata", None) or ""
        if meta and isinstance(meta, str) and meta.strip().startswith("{"):
            try:
                data = json.loads(meta)
                sid = str(data.get("session_id") or sid)
                uid = str(data.get("user_id") or uid)
                mode = str(data.get("approval_mode") or mode)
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
    return {
        "session_id": sid,
        "user_id": uid,
        "approval_mode": mode,
        "_tool_trail": [],
    }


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
        if text:
            agent.on_assistant_item(str(text))

    @session.on("agent_state_changed")
    def _on_agent_state(ev) -> None:  # noqa: ANN001
        old = str(getattr(ev, "old_state", None) or "")
        new = str(getattr(ev, "new_state", None) or "")
        if old == "speaking" and new == "listening":
            agent.on_barge_in()

    @session.on("close")
    def _on_close(ev) -> None:  # noqa: ANN001
        agent.on_session_close()

    await session.start(
        room=ctx.room,
        agent=agent,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
