"""External agent-canvas bridge: contract types + injectable client."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

BridgePhase = Literal["pre_turn", "post_draft"]
EventCallback = Callable[[dict[str, Any]], None]


class BridgeContextConfig(BaseModel):
    n_last_turns: int = 6
    include: tuple[str, ...] = ("user", "assistant", "tool")


BRIDGE_N_LAST_TURNS_MAX = 32
BRIDGE_MAX_ROUNDS_MAX = 16
PreTurnOnReject = Literal["continue", "abort_turn"]
# jit = foreground SSE (agents/chat/completions); workflow_run = background Conductor dispatch + wait.
BridgeExecution = Literal["jit", "workflow_run"]


class BridgeBinding(BaseModel):
    """One external-reasoning binding (pre_turn or post_draft)."""

    model_config = {"extra": "ignore"}

    enabled: bool = False
    canvas_id: str = ""
    # Foreground (jit) vs background (workflow-runs + poll).
    execution: BridgeExecution = "jit"
    max_rounds: int = 1
    on_reject: PreTurnOnReject = "continue"
    context: BridgeContextConfig = Field(default_factory=BridgeContextConfig)

    def is_active(self) -> bool:
        """True only when explicitly enabled and a canvas/agent id is set."""
        return bool(self.enabled) and bool((self.canvas_id or "").strip())


class BridgesConfig(BaseModel):
    """Profile / session / turn overlay for external reasoning calls."""

    model_config = {"extra": "ignore"}

    pre_turn: BridgeBinding = Field(default_factory=BridgeBinding)
    post_draft: BridgeBinding = Field(default_factory=BridgeBinding)

    def any_active(self) -> bool:
        return self.pre_turn.is_active() or self.post_draft.is_active()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_mapping(cls, data: Any | None) -> BridgesConfig:
        if data is None:
            return cls()
        if isinstance(data, BridgesConfig):
            return data.model_copy(deep=True)
        if isinstance(data, BridgeBinding):
            return cls()
        if not isinstance(data, Mapping):
            return cls()
        return cls.model_validate(dict(data))


def _phase_overlay(
    base: dict[str, Any], override: Mapping[str, Any] | None
) -> dict[str, Any]:
    if not override:
        return base
    merged = dict(base)
    for key, value in dict(override).items():
        if key == "context":
            if value is None:
                continue
            if isinstance(value, BaseModel):
                merged["context"] = value.model_dump()
            elif isinstance(value, Mapping):
                merged["context"] = dict(value)
            else:
                continue
        else:
            merged[key] = value
    return merged


def overlay_bridges(
    base: BridgesConfig | Mapping[str, Any] | None,
    override: BridgesConfig | Mapping[str, Any] | None,
    *,
    unset_only: bool = False,
) -> BridgesConfig:
    """Replace whole fields present on override; nested ``context`` replaces entirely."""
    root = BridgesConfig.from_mapping(base)
    if override is None:
        return root
    if isinstance(override, BridgesConfig):
        ov: dict[str, Any] = (
            override.model_dump(exclude_unset=True)
            if unset_only
            else override.model_dump()
        )
    elif isinstance(override, Mapping):
        ov = dict(override)
    else:
        return root
    out = root.model_dump()
    for phase in ("pre_turn", "post_draft"):
        if phase not in ov or ov[phase] is None:
            continue
        phase_ov = ov[phase]
        if isinstance(phase_ov, BaseModel):
            phase_ov = (
                phase_ov.model_dump(exclude_unset=True)
                if unset_only
                else phase_ov.model_dump()
            )
        if not isinstance(phase_ov, Mapping):
            continue
        out[phase] = _phase_overlay(out[phase], phase_ov)
    return BridgesConfig.model_validate(out)


def _clamp_binding(binding: BridgeBinding) -> BridgeBinding:
    n = int(binding.context.n_last_turns or 0)
    if n < 0:
        n = 0
    if n > BRIDGE_N_LAST_TURNS_MAX:
        logger.info(
            "bridge n_last_turns=%s clamped to %s", n, BRIDGE_N_LAST_TURNS_MAX
        )
        n = BRIDGE_N_LAST_TURNS_MAX
    rounds = int(binding.max_rounds or 1)
    if rounds < 1:
        rounds = 1
    if rounds > BRIDGE_MAX_ROUNDS_MAX:
        logger.info(
            "bridge max_rounds=%s clamped to %s", rounds, BRIDGE_MAX_ROUNDS_MAX
        )
        rounds = BRIDGE_MAX_ROUNDS_MAX
    include = tuple(
        str(x).strip().lower()
        for x in (binding.context.include or ())
        if str(x).strip()
    ) or ("user", "assistant", "tool")
    on_reject = binding.on_reject if binding.on_reject in ("continue", "abort_turn") else "continue"
    execution = binding.execution if binding.execution in ("jit", "workflow_run") else "jit"
    return binding.model_copy(
        update={
            "max_rounds": rounds,
            "on_reject": on_reject,
            "execution": execution,
            "canvas_id": (binding.canvas_id or "").strip(),
            "context": BridgeContextConfig(n_last_turns=n, include=include),
        }
    )


def resolve_bridges(
    profile: BridgesConfig | Mapping[str, Any] | None = None,
    session: BridgesConfig | Mapping[str, Any] | None = None,
    turn: BridgesConfig | Mapping[str, Any] | None = None,
) -> BridgesConfig:
    """Profile → session → turn (field replace). Missing layers = no-op.

    Default / absent config keeps both phases inactive → agent behaves as before.
    """
    effective = overlay_bridges(BridgesConfig(), profile)
    effective = overlay_bridges(effective, session)
    # Turn payload may be sparse (only set fields).
    if isinstance(turn, BridgesConfig):
        effective = overlay_bridges(effective, turn, unset_only=True)
    else:
        effective = overlay_bridges(effective, turn)
    return BridgesConfig(
        pre_turn=_clamp_binding(effective.pre_turn),
        post_draft=_clamp_binding(effective.post_draft),
    )





def _role_of_message(msg: Any) -> str:
    """Normalize HistoryMessage / LC / dict role to user|assistant|tool|system."""
    if msg is None:
        return ""
    if isinstance(msg, Mapping):
        role = str(msg.get("role") or "").strip().lower()
    else:
        role = str(getattr(msg, "role", "") or "").strip().lower()
        if not role:
            name = type(msg).__name__
            if name in ("HumanMessage",):
                role = "user"
            elif name in ("AIMessage",):
                role = "assistant"
            elif name in ("ToolMessage",):
                role = "tool"
            elif name in ("SystemMessage",):
                role = "system"
    if role in ("human",):
        return "user"
    if role in ("ai",):
        return "assistant"
    return role


def _content_of_message(msg: Any) -> str:
    if msg is None:
        return ""
    if isinstance(msg, Mapping):
        content = msg.get("content")
    else:
        content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text") or p.get("content") or ""))
            else:
                parts.append(str(p))
        return "".join(parts)
    return "" if content is None else str(content)


def _message_to_bridge_dict(msg: Any) -> dict[str, Any] | None:
    role = _role_of_message(msg)
    if not role:
        return None
    out: dict[str, Any] = {
        "role": role,
        "content": _content_of_message(msg),
    }
    tool_name = ""
    tool_call_id = ""
    tool_calls_json = ""
    if isinstance(msg, Mapping):
        tool_name = str(msg.get("tool_name") or msg.get("name") or "")
        tool_call_id = str(msg.get("tool_call_id") or "")
        raw_tc = msg.get("tool_calls_json") or msg.get("tool_calls")
        if isinstance(raw_tc, str):
            tool_calls_json = raw_tc
        elif raw_tc is not None:
            try:
                tool_calls_json = json.dumps(raw_tc, ensure_ascii=False)
            except Exception:  # noqa: BLE001
                tool_calls_json = str(raw_tc)
    else:
        tool_name = str(
            getattr(msg, "tool_name", "") or getattr(msg, "name", "") or ""
        )
        tool_call_id = str(getattr(msg, "tool_call_id", "") or "")
        tool_calls_json = str(getattr(msg, "tool_calls_json", "") or "")
        if not tool_calls_json:
            tcs = getattr(msg, "tool_calls", None)
            if tcs:
                try:
                    serializable = []
                    for tc in tcs:
                        if isinstance(tc, dict):
                            serializable.append(tc)
                        else:
                            serializable.append(
                                {
                                    "id": getattr(tc, "id", "") or "",
                                    "name": getattr(tc, "name", "") or "",
                                    "args": getattr(tc, "args", {}) or {},
                                }
                            )
                    tool_calls_json = json.dumps(serializable, ensure_ascii=False)
                except Exception:  # noqa: BLE001
                    tool_calls_json = ""
    if tool_name:
        out["tool_name"] = tool_name
        out["name"] = tool_name
    if tool_call_id:
        out["tool_call_id"] = tool_call_id
    if tool_calls_json:
        out["tool_calls_json"] = tool_calls_json
    return out


def pack_bridge_context(
    *,
    structured_turns: Sequence[Sequence[Any]] | None,
    n_last_turns: int,
    include: Sequence[str] | None,
    in_turn_messages: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Pack recent structured turns (+ optional in-turn trail) for BridgeInput.context.

    Does not touch OpenSearch — callers pass turns already loaded for floors.
    """
    include_set = {
        str(x).strip().lower()
        for x in (include or ("user", "assistant", "tool"))
        if str(x).strip()
    } or {"user", "assistant", "tool"}
    n = int(n_last_turns or 0)
    if n < 0:
        n = 0
    if n > BRIDGE_N_LAST_TURNS_MAX:
        n = BRIDGE_N_LAST_TURNS_MAX

    turns = list(structured_turns or [])
    if n == 0:
        selected: list[Sequence[Any]] = []
    else:
        selected = turns[-n:] if len(turns) > n else turns

    out: list[dict[str, Any]] = []
    for group in selected:
        for msg in group or []:
            row = _message_to_bridge_dict(msg)
            if row is None:
                continue
            if row["role"] not in include_set:
                continue
            out.append(row)

    for msg in in_turn_messages or []:
        row = _message_to_bridge_dict(msg)
        if row is None:
            continue
        if row["role"] not in include_set:
            continue
        out.append(row)
    return out


class BridgeInput(BaseModel):
    """Harness → external agent (POST /agents/chat/completions inputs)."""

    round: int = 1
    max_rounds: int = 1
    phase: BridgePhase = "post_draft"
    session_id: str = ""
    user_text: str = ""
    draft: str = ""
    context: dict[str, Any] = Field(default_factory=dict)

    def to_inputs(self) -> dict[str, Any]:
        return {
            "round": int(self.round),
            "max_rounds": int(self.max_rounds),
            "phase": self.phase,
            "session_id": self.session_id,
            "user_text": self.user_text,
            "draft": self.draft,
            "context": dict(self.context or {}),
        }


class BridgeOutput(BaseModel):
    """External agent → harness final (not reasoning SSE events)."""

    approved: bool = True
    feedback: Any = None
    persist_history: bool = False
    history_content: str | None = None
    # Set when execution=workflow_run (Conductor run id).
    workflow_run_id: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: Any) -> BridgeOutput:
        """Parse final payload; on invalid/missing approved → approved=True."""
        if payload is None:
            return cls(approved=True, feedback=None, raw={})
        if isinstance(payload, str):
            text = payload.strip()
            if not text:
                return cls(approved=True, raw={})
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                return cls(approved=True, feedback=payload, raw={"content": payload})
        if not isinstance(payload, dict):
            return cls(approved=True, feedback=payload, raw={"value": payload})
        raw = dict(payload)
        candidate = raw
        for key in ("structured", "bridge", "data", "output"):
            nested = raw.get(key)
            if isinstance(nested, dict) and (
                "approved" in nested
                or "feedback" in nested
                or "persist_history" in nested
            ):
                candidate = nested
                break
        if "approved" not in candidate:
            logger.warning("bridge final missing approved; treating as approved")
            return cls(
                approved=True,
                feedback=candidate.get("feedback"),
                persist_history=bool(candidate.get("persist_history", False)),
                history_content=_as_opt_str(candidate.get("history_content")),
                raw=raw,
            )
        approved = candidate.get("approved")
        if not isinstance(approved, bool):
            logger.warning("bridge final approved not bool; treating as approved")
            approved = True
        return cls(
            approved=approved,
            feedback=candidate.get("feedback"),
            persist_history=bool(candidate.get("persist_history", False)),
            history_content=_as_opt_str(candidate.get("history_content")),
            raw=raw,
        )


def _as_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)



def history_content_from_output(out: "BridgeOutput") -> str:
    """Text for an opted-in history row from a bridge final."""
    if out.history_content is not None and str(out.history_content).strip():
        return str(out.history_content).strip()
    feedback = out.feedback
    if feedback is None:
        return ""
    if isinstance(feedback, str):
        return feedback.strip()
    try:
        return json.dumps(feedback, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return str(feedback)


def feedback_as_system_text(feedback: Any) -> str:
    """Render bridge feedback for System inject (no judge wording)."""
    if feedback is None:
        return ""
    if isinstance(feedback, str):
        return feedback.strip()
    try:
        return json.dumps(feedback, ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return str(feedback).strip()


class BridgeRunHandle(BaseModel):
    """Opaque handle for a non-resumable in-flight bridge call."""

    agent_id: str
    session_id: str = ""
    phase: BridgePhase = "post_draft"
    round: int = 1
    execution: BridgeExecution = "jit"
    workflow_run_id: str = ""


class AgentBridgeClient(ABC):
    """Injectable façade for external reasoning agents (canvas-as-agent)."""

    @abstractmethod
    def run(
        self,
        agent_id: str,
        bridge_input: BridgeInput,
        *,
        stream: bool = True,
        on_event: EventCallback | None = None,
        user_id: str | None = None,
        execution: BridgeExecution | str = "jit",
    ) -> BridgeOutput:
        """Invoke external agent; jit streams SSE, workflow_run dispatches+waits."""

    def stop(self, handle: BridgeRunHandle | None = None) -> None:
        """Cancel in-flight agent run.

        Agent chat API has no stop endpoint yet — default is a no-op stub.
        Concrete clients may locally abort wait/stream when possible.
        """
        logger.info(
            "agent bridge stop stub (no agent API stop yet) handle=%s",
            handle,
        )


class StubAgentBridgeClient(AgentBridgeClient):
    """Always-approve stub when AZM agent client is not configured."""

    def run(
        self,
        agent_id: str,
        bridge_input: BridgeInput,
        *,
        stream: bool = True,
        on_event: EventCallback | None = None,
        user_id: str | None = None,
        execution: BridgeExecution | str = "jit",
    ) -> BridgeOutput:
        _ = execution
        if on_event is not None:
            on_event(
                {
                    "event": "status",
                    "message": f"stub bridge skip agent_id={agent_id}",
                }
            )
        return BridgeOutput(
            approved=True,
            feedback=None,
            persist_history=False,
            raw={
                "stub": True,
                "agent_id": agent_id,
                "input": bridge_input.to_inputs(),
            },
        )


class AzmAgentBridgeClient(AgentBridgeClient):
    """
    Calls ``AzmAgentClient.jit_run`` (agent completions, not workflow-runs).
    Bridges are hooks for the main agent call, for usecases such as rubric, judge, etc.
    it triggers workflows agent on Azm canvas, jit(foreground, emits event to the user as they arrive) and workflow run(background)
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._abort = False
        self._run_handle: dict[str, Any] | None = None

    def run(
        self,
        agent_id: str,
        bridge_input: BridgeInput,
        *,
        stream: bool = True,
        on_event: EventCallback | None = None,
        user_id: str | None = None,
        execution: BridgeExecution | str = "jit",
    ) -> BridgeOutput:
        self._abort = False
        aid = (agent_id or "").strip()
        if not aid:
            logger.warning("bridge run missing agent_id; treating as approved")
            return BridgeOutput(approved=True, raw={"error": "missing agent_id"})

        mode = (execution or "jit").strip().lower()
        if mode not in ("jit", "workflow_run"):
            mode = "jit"
        inputs = bridge_input.to_inputs()
        query = (bridge_input.user_text or bridge_input.draft or "").strip() or None
        try:
            if mode == "workflow_run":
                return self._run_workflow(
                    aid,
                    inputs=inputs,
                    on_event=on_event,
                )
            if stream:
                return self._run_stream(
                    aid,
                    inputs=inputs,
                    query=query,
                    session_id=bridge_input.session_id or None,
                    user_id=user_id,
                    on_event=on_event,
                )
            result = self._client.jit_run(
                aid,
                query=query,
                inputs=inputs,
                session_id=bridge_input.session_id or None,
                stream=False,
                user_id=user_id,
            )
            return BridgeOutput.from_payload(result)
        except Exception:  # noqa: BLE001
            logger.exception("Azm agent bridge run failed agent_id=%s", aid)
            return BridgeOutput(approved=True, raw={"error": "bridge_run_failed"})

    def stop(self, handle: BridgeRunHandle | None = None) -> None:
        self._abort = True
        logger.info(
            "Azm agent bridge stop stub (local abort only) handle=%s",
            handle,
        )


    def _run_workflow(
        self,
        agent_id: str,
        *,
        inputs: dict[str, Any],
        on_event: EventCallback | None,
    ) -> BridgeOutput:
        """Background path: POST workflow-runs then poll wait_run for final."""
        try:
            handle = self._client.run_workflow(agent_id, inputs=inputs)
        except Exception:  # noqa: BLE001
            logger.exception("Azm workflow_run dispatch failed agent_id=%s", agent_id)
            return BridgeOutput(approved=True, raw={"error": "workflow_dispatch_failed"})
        if not isinstance(handle, dict):
            handle = {"data": handle}
        run_id = (
            handle.get("workflow_run_id")
            or handle.get("id")
            or handle.get("workflow_engine_run_id")
        )
        run_id_s = "" if run_id is None else str(run_id)
        if on_event is not None:
            try:
                on_event({"event": "workflow_dispatched", "data": handle})
            except Exception:  # noqa: BLE001
                logger.exception("bridge on_event failed")
        if not run_id_s:
            logger.warning("workflow_run missing run id; treating as approved")
            return BridgeOutput(
                approved=True,
                workflow_run_id="",
                raw={"error": "missing_run_id", "handle": handle},
            )
        self._run_handle = {
            "agent_id": agent_id,
            "run_id": run_id_s,
            "execution": "workflow_run",
        }
        try:
            if self._abort:
                return BridgeOutput(
                    approved=True,
                    workflow_run_id=run_id_s,
                    raw={"error": "aborted", "handle": handle},
                )
            result = self._client.wait_run(agent_id, run_id_s)
        except Exception:  # noqa: BLE001
            logger.exception("Azm workflow_run wait failed agent_id=%s", agent_id)
            return BridgeOutput(
                approved=True,
                workflow_run_id=run_id_s,
                raw={"error": "workflow_wait_failed", "handle": handle},
            )
        if on_event is not None:
            try:
                on_event(
                    {
                        "event": "workflow_completed",
                        "data": result if isinstance(result, dict) else {},
                    }
                )
            except Exception:  # noqa: BLE001
                logger.exception("bridge on_event failed")
        payload: Any = result
        if isinstance(result, dict):
            payload = (
                result.get("structured")
                or result.get("output")
                or result.get("data")
                or result.get("content")
                or result
            )
        out = BridgeOutput.from_payload(payload)
        out.workflow_run_id = run_id_s
        if isinstance(out.raw, dict) and "handle" not in out.raw:
            out.raw = {**out.raw, "workflow_handle": handle}
        return out

    def _run_stream(
        self,
        agent_id: str,
        *,
        inputs: dict[str, Any],
        query: str | None,
        session_id: str | None,
        user_id: str | None,
        on_event: EventCallback | None,
    ) -> BridgeOutput:
        events: Iterator[dict[str, Any]] = self._client.jit_run(
            agent_id,
            query=query,
            inputs=inputs,
            session_id=session_id,
            stream=True,
            user_id=user_id,
        )
        last_structured: Any = None
        last_content: Any = None
        for ev in events:
            if self._abort:
                logger.info("bridge stream aborted locally agent_id=%s", agent_id)
                break
            if not isinstance(ev, dict):
                continue
            if on_event is not None:
                try:
                    on_event(ev)
                except Exception:  # noqa: BLE001
                    logger.exception("bridge on_event failed")
            if "structured" in ev:
                last_structured = ev.get("structured")
            if "content" in ev:
                last_content = ev.get("content")
            data = ev.get("data")
            if isinstance(data, dict):
                if "structured" in data:
                    last_structured = data.get("structured")
                if "content" in data:
                    last_content = data.get("content")
        if last_structured is not None:
            return BridgeOutput.from_payload(last_structured)
        if isinstance(last_content, (dict, str)):
            return BridgeOutput.from_payload(last_content)
        return BridgeOutput(approved=True, raw={"stream_empty": True})
