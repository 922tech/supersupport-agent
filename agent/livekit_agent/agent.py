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

from harness.session import (  # noqa: E402
    HarnessSession,
    get_harness_session,
    normalize_mcp_servers,
)
from harness.tools import list_openai_tools  # noqa: E402
from harness.cipher import mcp_headers_from_sealed  # noqa: E402
from harness.turn_scope import make_turn_scope, normalize_mcp_tools  # noqa: E402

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
                trail = ud.setdefault("_tool_trail", [])
                if not isinstance(trail, list):
                    trail = []
                    ud["_tool_trail"] = trail
                args = raw_arguments if isinstance(raw_arguments, dict) else {}
                try:
                    scope = _turn_scope_from_userdata(ud)
                    out = get_harness_session().invoke_tool(
                        tool_name,
                        {k: v for k, v in args.items()},
                        session_id=scope.session_id,
                        user_id=scope.user_id,
                        approval_mode=scope.approval_mode,
                        turn_scope=scope,
                    )
                except Exception as exc:  # noqa: BLE001
                    out = json.dumps({"ok": False, "error": str(exc)})
                text = out if isinstance(out, str) else json.dumps(out)
                fc = getattr(context, "function_call", None)
                call_id = str(getattr(fc, "call_id", "") or "").strip()
                raw_args = getattr(fc, "arguments", None)
                if raw_args is None:
                    arguments: dict[str, object] = dict(args)
                elif isinstance(raw_args, dict):
                    arguments = dict(raw_args)
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        arguments = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
                    except Exception:  # noqa: BLE001
                        arguments = {"_raw": raw_args}
                else:
                    arguments = dict(args)
                trail.append(
                    {
                        "name": tool_name,
                        "call_id": call_id,
                        "arguments": arguments,
                        "content": text,
                    }
                )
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
        return _turn_scope_from_userdata(_session_userdata(self.session))

    def _voice_instructions(self) -> str:
        """Same floors as /v1/turn, flattened for Realtime instructions."""
        try:
            scope = self._turn_scope()
            ud = _session_userdata(self.session)
            prompt = str(ud.get("system_prompt") or "").strip() or LIVE_INSTRUCTIONS
            return self._session.voice_instructions(
                scope.session_id or "live",
                self._turn_user or "",
                user_id=scope.user_id,
                system_prompt=prompt,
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
            try:
                self._commit_history("", interrupted=True)
            except Exception:  # noqa: BLE001
                logger.exception("commit on session close failed")
        # Activity may already be torn down — never touch self.session here.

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


def _json_object(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except Exception:  # noqa: BLE001
                return {}
            if isinstance(data, dict):
                return data
    return {}


def _merge_handshake(*sources: dict[str, Any]) -> dict[str, Any]:
    """Later sources win (job dispatch overrides room/participant)."""
    out: dict[str, Any] = {}
    for src in sources:
        for key, val in src.items():
            if val is None:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            out[key] = val
    return out


def _coerce_mapping(raw: object) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            data = json.loads(text)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(data, dict):
            return data
    return None


def _turn_scope_from_userdata(ud: dict[str, Any]):
    """Build TurnScope from call-lifetime worker userdata (no re-decrypt)."""
    return make_turn_scope(
        session_id=str(ud.get("session_id") or "") or "live",
        user_id=str(ud.get("user_id") or ""),
        approval_mode=str(ud.get("approval_mode") or "") or None,
        mcp_tools=ud.get("mcp_tools"),
        bound_mcp_tools=ud.get("bound_mcp_tools"),
        mcp_headers=dict(ud.get("mcp_headers") or {}),
        mcp_servers=dict(ud.get("mcp_servers") or {}),
    )


def _handshake_userdata(ctx: JobContext) -> dict[str, Any]:
    """Parse LiveKit handshake → worker userdata.

    Expected job/room/participant JSON fields (sealed creds once per call):
      session_id, user_id, approval_mode, system_prompt,
      mcp_servers: {name: http(s) URL},
      mcp_tools: {server: [tools]|\"all\"} | \"all\",
      mcp_key_alias + mcp_credentials (X25519 sealed headers JSON)

    Decrypted headers land in ``mcp_headers`` (RAM only). Ciphertext is not kept.
    If ``session_id`` maps to a harness session, its servers/prompt fill gaps.
    """
    room = ctx.room
    participant_bits: dict[str, Any] = {}
    for p in room.remote_participants.values():
        attrs = getattr(p, "attributes", None) or {}
        if isinstance(attrs, dict):
            participant_bits = _merge_handshake(participant_bits, dict(attrs))
        participant_bits = _merge_handshake(
            participant_bits, _json_object(getattr(p, "metadata", None) or "")
        )
        if participant_bits.get("user_id") or participant_bits.get("userId"):
            break

    room_bits = _json_object(getattr(room, "metadata", None) or "")
    job_bits = _json_object(getattr(getattr(ctx, "job", None), "metadata", None) or "")
    raw = _merge_handshake(participant_bits, room_bits, job_bits)

    sid = str(
        raw.get("session_id")
        or raw.get("sessionId")
        or (room.name or "")
        or ""
    ).strip()
    uid = str(raw.get("user_id") or raw.get("userId") or "").strip()
    mode = str(raw.get("approval_mode") or raw.get("approvalMode") or "").strip()
    prompt = str(raw.get("system_prompt") or raw.get("systemPrompt") or "").strip()

    servers_raw = _coerce_mapping(raw.get("mcp_servers") or raw.get("mcpServers"))
    tools_raw = raw.get("mcp_tools") if "mcp_tools" in raw else raw.get("mcpTools")
    if isinstance(tools_raw, str) and tools_raw.strip().startswith("{"):
        tools_raw = _coerce_mapping(tools_raw)

    try:
        mcp_servers = normalize_mcp_servers(servers_raw)
    except ValueError:
        logger.exception("invalid mcp_servers in LiveKit handshake")
        mcp_servers = {}

    try:
        mcp_tools = normalize_mcp_tools(tools_raw)
    except ValueError:
        logger.exception("invalid mcp_tools in LiveKit handshake")
        mcp_tools = normalize_mcp_tools(None)

    alias = str(raw.get("mcp_key_alias") or raw.get("mcpKeyAlias") or "").strip() or None
    creds = str(raw.get("mcp_credentials") or raw.get("mcpCredentials") or "").strip() or None
    try:
        mcp_headers = mcp_headers_from_sealed(alias, creds)
    except Exception:  # noqa: BLE001
        logger.exception("mcp credential decrypt failed for livekit session=%s", sid)
        raise

    # Session bootstrap fills servers + F0 when Nest created /v1/sessions first.
    hs = get_harness_session()
    if sid:
        cfg = hs.get_session_config(sid)
        if cfg is not None:
            if not mcp_servers:
                mcp_servers = dict(cfg.mcp_servers)
            if not prompt:
                prompt = (cfg.system_prompt or "").strip()

    return {
        "session_id": sid,
        "user_id": uid,
        "approval_mode": mode,
        "system_prompt": prompt,
        "mcp_servers": mcp_servers,
        "mcp_tools": {k: list(v) for k, v in mcp_tools.items()},
        "mcp_headers": mcp_headers,
        "mcp_auth": bool(mcp_headers),
        "_tool_trail": [],
    }


server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    from harness.config import warn_if_nonstandard_llm_provider

    warn_if_nonstandard_llm_provider()
    await ctx.connect()
    userdata = _handshake_userdata(ctx)
    logger.info(
        "livekit session start room=%s session_id=%s user_id=%s mcp_servers=%s mcp_auth=%s",
        ctx.room.name,
        userdata.get("session_id"),
        userdata.get("user_id"),
        sorted((userdata.get("mcp_servers") or {}).keys()),
        bool(userdata.get("mcp_auth")),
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

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev) -> None:  # noqa: ANN001
        # Realtime server-VAD never calls on_user_turn_completed; keep _turn_user in sync.
        if not getattr(ev, "is_final", False):
            return
        text = str(getattr(ev, "transcript", None) or "").strip()
        if text:
            agent._turn_user = text
            agent._interrupted = False
            agent._committed_for_turn = False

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
