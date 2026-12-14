"""Controlled scenario abstractions for Behave e2e.

ScenarioCase  — what a Feature declares (meta/setup/script/expect/run)
World         — apply setup/seed against harness + stub MCP
ScenarioTrace — local NDJSON run log (not Langfuse; Gate-2 export seam)
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

Risk = Literal["read", "write", "destructive"]
StepKind = Literal["turn", "fill", "resume", "wait_checkpoint", "tool_call"]


def slugify_id(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "scenario"


def risk_threshold(risk: Risk) -> float:
    if risk in ("write", "destructive"):
        return 1.0
    return 0.8


# ---------------------------------------------------------------------------
# Case contract
# ---------------------------------------------------------------------------


@dataclass
class Meta:
    id: str = ""
    title: str = ""
    tags: list[str] = field(default_factory=list)
    risk: Risk = "read"
    description: str = ""


@dataclass
class LedgerSeed:
    key: str
    value: str
    description: str = ""


@dataclass
class MemorySeed:
    user_md: str = ""
    agent_md: str = ""


@dataclass
class HistorySeedMessage:
    """One OpenSearch history row to append before turn 1."""
    role: str  # user | assistant | tool | system
    content: str
    turn_index: int | None = None
    tool_name: str = ""
    tool_call_id: str = ""
    tool_calls_json: str = ""


@dataclass
class CheckpointSeed:
    """Latest checkpoint snapshot for the session (compression / HITL / floors).

    Omit entirely when the case starts with an empty session.
    World writes via CheckpointRepository.append(refresh=True).
    """
    status: str = "complete"  # complete | awaiting_confirmation | …
    turn_index: int = 0
    user_text: str = ""
    reply: str = ""
    was_compressed: bool = False
    compressed_through: int = -1
    # Context floors (F0–F4-ish); empty string = unset
    compressed: str = ""
    user_md: str = ""
    agent_md: str = ""
    confirmation_id: str = ""
    pending: dict[str, Any] = field(default_factory=dict)
    mcp_auth: bool = False
    mcp_tools: dict[str, Any] = field(default_factory=dict)
    extra_floors: dict[str, str] = field(default_factory=dict)


@dataclass
class Seed:
    ledger: list[LedgerSeed] = field(default_factory=list)
    memory: MemorySeed = field(default_factory=MemorySeed)
    history: list[HistorySeedMessage] = field(default_factory=list)
    checkpoint: CheckpointSeed | None = None


@dataclass
class Setup:
    user_id: str = ""
    system_prompt: str = "You are the QA harness agent."
    middle_n: int = 4
    context_window_budget: int = 200
    max_messages: int = 100
    memory_enabled: bool = True
    ltm_enabled: bool = True
    mcp_servers: dict[str, str] = field(default_factory=dict)
    mcp_tools: str | dict[str, list[str]] = "all"
    approval_mode: str = "confirm"
    mcp_auth: bool = False
    seed: Seed = field(default_factory=Seed)
    hooks: dict[str, Any] = field(default_factory=dict)


@dataclass
class Step:
    kind: StepKind
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExpectState:
    checkpoint_status: list[str] = field(default_factory=list)
    was_compressed: bool | None = None
    ledger: dict[str, str] = field(default_factory=dict)  # key -> value
    ledger_absent: list[str] = field(default_factory=list)
    mcp_calls_min: int | None = None
    mcp_last_args: dict[str, Any] = field(default_factory=dict)
    clean_session_files: bool = True


@dataclass
class ExpectTrajectory:
    required_tools: list[str] = field(default_factory=list)
    forbidden_tools: list[str] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    paused_before_write: bool | None = None


@dataclass
class Expect:
    state: ExpectState = field(default_factory=ExpectState)
    trajectory: ExpectTrajectory = field(default_factory=ExpectTrajectory)
    rubric: list[str] = field(default_factory=list)  # Gate 2 ids only


@dataclass
class RunPolicy:
    repeats: int = 1
    pass_threshold: float | None = None
    llm: str = "mock"  # mock | real | any
    # Declared chat model for @real (same id as harness OPENROUTER_MODEL).
    # Overridden by behave -D model=... / E2E_MODEL when set.
    model: str = ""
    timeout_s: float = 120.0

    def effective_threshold(self, risk: Risk) -> float:
        if self.pass_threshold is not None:
            return self.pass_threshold
        return risk_threshold(risk)


@dataclass
class ScenarioCase:
    meta: Meta = field(default_factory=Meta)
    setup: Setup = field(default_factory=Setup)
    script: list[Step] = field(default_factory=list)
    expect: Expect = field(default_factory=Expect)
    run: RunPolicy = field(default_factory=RunPolicy)

    @classmethod
    def empty(cls, *, title: str = "", tags: list[str] | None = None) -> ScenarioCase:
        tags = list(tags or [])
        risk: Risk = "read"
        for t in tags:
            if t.startswith("risk-") and t[5:] in ("read", "write", "destructive"):
                risk = t[5:]  # type: ignore[assignment]
        return cls(
            meta=Meta(id=slugify_id(title), title=title, tags=tags, risk=risk),
        )


# ---------------------------------------------------------------------------
# Trace — local run log
# ---------------------------------------------------------------------------


class ScenarioTrace:
    """Append-only local events. Dump NDJSON on fail; export for Gate 2 later."""

    def __init__(self, scenario_id: str = "") -> None:
        self.scenario_id = scenario_id
        self.started_at = time.time()
        self.events: list[dict[str, Any]] = []

    def record(self, kind: str, **fields: Any) -> None:
        self.events.append(
            {
                "ts": time.time(),
                "kind": kind,
                "scenario_id": self.scenario_id,
                **fields,
            }
        )

    def tools(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("kind") == "tool"]

    def dump(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for ev in self.events:
                f.write(json.dumps(ev, default=str) + "\n")

    def as_openai_messages(self) -> list[dict[str, Any]]:
        """Best-effort trajectory export for Gate 2 (agentevals seam)."""
        out: list[dict[str, Any]] = []
        for ev in self.events:
            kind = ev.get("kind")
            if kind == "turn":
                text = ev.get("text") or ""
                if text:
                    out.append({"role": "user", "content": text})
                reply = ev.get("reply") or ""
                if reply:
                    out.append({"role": "assistant", "content": reply})
            elif kind == "tool":
                name = ev.get("name") or "tool"
                out.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": ev.get("id") or name,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(ev.get("args") or {}),
                                },
                            }
                        ],
                    }
                )
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": ev.get("id") or name,
                        "content": json.dumps(ev.get("result") or {}),
                    }
                )
        return out


# ---------------------------------------------------------------------------
# World — setup / seed
# ---------------------------------------------------------------------------


def _default_mcp_servers() -> dict[str, str]:
    url = (os.environ.get("E2E_MCP_URL") or "http://127.0.0.1:18081/mcp").strip()
    return {"qa-mcp": url}


def _mcp_admin_base() -> str:
    return (
        os.environ.get("E2E_MCP_ADMIN_URL") or "http://127.0.0.1:18082"
    ).rstrip("/")


class World:
    """Apply ScenarioCase.setup to the live harness + stub MCP sandbox."""

    def reset_mcp(self, trace: ScenarioTrace | None = None) -> None:
        try:
            httpx.post(f"{_mcp_admin_base()}/_mock/reset", timeout=5.0).raise_for_status()
            if trace is not None:
                trace.record("setup", action="mcp_reset")
        except Exception as exc:  # noqa: BLE001
            if trace is not None:
                trace.record("error", where="mcp_reset", error=str(exc))

    def seed_ledger(
        self,
        api: Any,
        session_id: str,
        entries: list[LedgerSeed],
        *,
        user_id: str = "",
        trace: ScenarioTrace | None = None,
    ) -> None:
        for e in entries:
            api.call_tool(
                "ledger_set",
                {
                    "key": e.key,
                    "value": e.value,
                    "description": e.description or e.key,
                },
                session_id=session_id,
                user_id=user_id,
            )
            if trace is not None:
                trace.record(
                    "seed",
                    target="ledger",
                    key=e.key,
                    value=e.value,
                )

    def seed_memory(
        self,
        api: Any,
        user_id: str,
        memory: MemorySeed,
        *,
        trace: ScenarioTrace | None = None,
    ) -> None:
        if memory.user_md:
            api.put_memory(target="user", content=memory.user_md, user_id=user_id)
            if trace is not None:
                trace.record("seed", target="memory_user", bytes=len(memory.user_md))
        if memory.agent_md:
            api.put_memory(target="agent", content=memory.agent_md, user_id=user_id)
            if trace is not None:
                trace.record("seed", target="memory_agent", bytes=len(memory.agent_md))


    def seed_history(
        self,
        session_id: str,
        messages: list[HistorySeedMessage],
        *,
        user_id: str = "",
        trace: ScenarioTrace | None = None,
    ) -> None:
        """Append history rows via shared OpenSearch (same indices as the API process)."""
        from harness.session import get_harness_session

        hs = get_harness_session()
        hs.history.ensure_ready()
        for msg in messages:
            kwargs: dict[str, Any] = {
                "refresh": True,
                "user_id": user_id,
                "tool_name": msg.tool_name,
                "tool_call_id": msg.tool_call_id,
                "tool_calls_json": msg.tool_calls_json,
            }
            if msg.turn_index is not None:
                kwargs["turn_index"] = msg.turn_index
            hs.history.append(session_id, msg.role, msg.content, **kwargs)
            if trace is not None:
                trace.record(
                    "seed",
                    target="history",
                    role=msg.role,
                    turn_index=msg.turn_index,
                    chars=len(msg.content or ""),
                )

    def seed_checkpoint(
        self,
        session_id: str,
        seed: CheckpointSeed,
        *,
        user_id: str = "",
        trace: ScenarioTrace | None = None,
    ) -> None:
        """Write a searchable checkpoint snapshot for the session."""
        from harness.session import get_harness_session
        from harness.state import checkpoint_doc

        hs = get_harness_session()
        hs.checkpoint.ensure_ready()
        state: dict[str, Any] = {
            "session_id": session_id,
            "user_id": user_id,
            "user_text": seed.user_text,
            "reply": seed.reply,
            "status": seed.status,
            "confirmation_id": seed.confirmation_id,
            "pending": dict(seed.pending or {}),
            "mcp_auth": bool(seed.mcp_auth),
            "mcp_tools": dict(seed.mcp_tools or {}),
            "was_compressed": bool(seed.was_compressed),
            "compressed_through": int(seed.compressed_through),
            "compressed": seed.compressed,
            "user_md": seed.user_md,
            "agent_md": seed.agent_md,
        }
        state.update({k: v for k, v in (seed.extra_floors or {}).items() if v})
        doc = checkpoint_doc(
            state,
            turn_index=int(seed.turn_index),
            status=seed.status,
        )
        hs.checkpoint.append(session_id, doc, refresh=True)
        if trace is not None:
            trace.record(
                "seed",
                target="checkpoint",
                status=seed.status,
                turn_index=seed.turn_index,
                was_compressed=seed.was_compressed,
                compressed_through=seed.compressed_through,
            )

    def apply(self, context: Any, setup: Setup) -> None:
        """Reset MCP → create session → seed. Stash ids on behave context."""
        from support.api_client import HarnessApi

        trace: ScenarioTrace | None = getattr(context, "trace", None)
        if not getattr(context, "api", None):
            context.api = HarnessApi(context.e2e.base_url)
        api = context.api

        self.reset_mcp(trace)

        servers = dict(setup.mcp_servers) if setup.mcp_servers else _default_mcp_servers()
        sid = (
            f"qa-{context.e2e.run_id}-scen-"
            f"{uuid.uuid4().hex[:8]}"
        )
        payload = {
            "system_prompt": setup.system_prompt,
            "mcp_servers": servers,
            "max_messages": setup.max_messages,
            "memory_enabled": setup.memory_enabled,
            "ltm_enabled": setup.ltm_enabled,
            "compress_prompt": "",
            "compress": {},
            "middle_n": setup.middle_n,
            "context_window_budget": setup.context_window_budget,
            "session_id": sid,
        }
        body = api.create_session(payload)
        context.session_id = body["session_id"]
        context.user_id = setup.user_id
        context.session = body
        context.approval_mode = setup.approval_mode
        context.mcp_tools = setup.mcp_tools
        context.mcp_auth = setup.mcp_auth

        if trace is not None:
            trace.record(
                "setup",
                action="session_created",
                session_id=context.session_id,
                user_id=setup.user_id,
                middle_n=setup.middle_n,
                context_window_budget=setup.context_window_budget,
                approval_mode=setup.approval_mode,
                mcp_servers=list(servers),
            )

        if setup.seed.ledger:
            self.seed_ledger(
                api,
                context.session_id,
                setup.seed.ledger,
                user_id=setup.user_id,
                trace=trace,
            )
        if setup.seed.memory.user_md or setup.seed.memory.agent_md:
            self.seed_memory(
                api, setup.user_id, setup.seed.memory, trace=trace
            )
        if setup.seed.history:
            self.seed_history(
                context.session_id,
                setup.seed.history,
                user_id=setup.user_id,
                trace=trace,
            )
        if setup.seed.checkpoint is not None:
            self.seed_checkpoint(
                context.session_id,
                setup.seed.checkpoint,
                user_id=setup.user_id,
                trace=trace,
            )




# ---------------------------------------------------------------------------
# YAML load
# ---------------------------------------------------------------------------

_E2E_ROOT = Path(__file__).resolve().parents[1]


def _as_dict(raw: Any) -> dict[str, Any]:
    return dict(raw) if isinstance(raw, dict) else {}


def _parse_seed(raw: Any) -> Seed:
    data = _as_dict(raw)
    ledger = [
        LedgerSeed(
            key=str(e["key"]),
            value=str(e["value"]),
            description=str(e.get("description") or ""),
        )
        for e in (data.get("ledger") or [])
        if isinstance(e, dict)
    ]
    mem_raw = _as_dict(data.get("memory"))
    memory = MemorySeed(
        user_md=str(mem_raw.get("user_md") or ""),
        agent_md=str(mem_raw.get("agent_md") or ""),
    )
    history = []
    for e in data.get("history") or []:
        if not isinstance(e, dict):
            continue
        ti = e.get("turn_index")
        history.append(
            HistorySeedMessage(
                role=str(e.get("role") or ""),
                content=str(e.get("content") or ""),
                turn_index=int(ti) if ti is not None and str(ti) != "" else None,
                tool_name=str(e.get("tool_name") or ""),
                tool_call_id=str(e.get("tool_call_id") or ""),
                tool_calls_json=str(e.get("tool_calls_json") or ""),
            )
        )
    cp = None
    if data.get("checkpoint") is not None:
        c = _as_dict(data.get("checkpoint"))
        known = {
            "status",
            "turn_index",
            "user_text",
            "reply",
            "was_compressed",
            "compressed_through",
            "compressed",
            "user_md",
            "agent_md",
            "confirmation_id",
            "mcp_auth",
            "mcp_tools",
            "pending",
            "extra_floors",
        }
        extra = {k: str(v) for k, v in c.items() if k not in known}
        extra.update({k: str(v) for k, v in _as_dict(c.get("extra_floors")).items()})
        cp = CheckpointSeed(
            status=str(c.get("status") or "complete"),
            turn_index=int(c.get("turn_index") or 0),
            user_text=str(c.get("user_text") or ""),
            reply=str(c.get("reply") or ""),
            was_compressed=bool(c.get("was_compressed") or False),
            compressed_through=int(c.get("compressed_through") or -1),
            compressed=str(c.get("compressed") or ""),
            user_md=str(c.get("user_md") or ""),
            agent_md=str(c.get("agent_md") or ""),
            confirmation_id=str(c.get("confirmation_id") or ""),
            pending=_as_dict(c.get("pending")),
            mcp_auth=bool(c.get("mcp_auth") or False),
            mcp_tools=_as_dict(c.get("mcp_tools")),
            extra_floors=extra,
        )
    return Seed(ledger=ledger, memory=memory, history=history, checkpoint=cp)


def _parse_setup(raw: Any) -> Setup:
    data = _as_dict(raw)
    return Setup(
        user_id=str(data.get("user_id") or ""),
        system_prompt=str(
            data.get("system_prompt") or "You are the QA harness agent."
        ),
        middle_n=int(data.get("middle_n") or 4),
        context_window_budget=int(data.get("context_window_budget") or 200),
        max_messages=int(data.get("max_messages") or 100),
        memory_enabled=bool(data.get("memory_enabled", True)),
        ltm_enabled=bool(data.get("ltm_enabled", True)),
        mcp_servers={
            str(k): str(v) for k, v in _as_dict(data.get("mcp_servers")).items()
        },
        mcp_tools=data.get("mcp_tools", "all"),
        approval_mode=str(data.get("approval_mode") or "confirm"),
        mcp_auth=bool(data.get("mcp_auth") or False),
        seed=_parse_seed(data.get("seed")),
        hooks=_as_dict(data.get("hooks")),
    )


def _parse_expect(raw: Any) -> Expect:
    data = _as_dict(raw)
    st = _as_dict(data.get("state"))
    tr = _as_dict(data.get("trajectory"))
    return Expect(
        state=ExpectState(
            checkpoint_status=list(st.get("checkpoint_status") or []),
            was_compressed=st.get("was_compressed"),
            ledger={str(k): str(v) for k, v in _as_dict(st.get("ledger")).items()},
            ledger_absent=[str(x) for x in (st.get("ledger_absent") or [])],
            mcp_calls_min=st.get("mcp_calls_min"),
            mcp_last_args=_as_dict(st.get("mcp_last_args")),
            clean_session_files=bool(st.get("clean_session_files", True)),
        ),
        trajectory=ExpectTrajectory(
            required_tools=[str(x) for x in (tr.get("required_tools") or [])],
            forbidden_tools=[str(x) for x in (tr.get("forbidden_tools") or [])],
            order=[str(x) for x in (tr.get("order") or [])],
            paused_before_write=tr.get("paused_before_write"),
        ),
        rubric=[str(x) for x in (data.get("rubric") or [])],
    )


def _parse_script(raw: Any) -> list[Step]:
    out: list[Step] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "")
        if kind not in ("turn", "fill", "resume", "wait_checkpoint", "tool_call"):
            continue
        payload = {k: v for k, v in item.items() if k != "kind"}
        out.append(Step(kind=kind, payload=payload))  # type: ignore[arg-type]
    return out


def resolve_scenario_path(path: str | Path) -> Path:
    """Resolve YAML path relative to tests/e2e when not absolute."""
    p = Path(path)
    if not p.is_absolute():
        p = _E2E_ROOT / p
    return p.resolve()


def load_scenario_case(path: str | Path) -> ScenarioCase:
    """Load a declarative ScenarioCase from YAML."""
    import yaml

    p = resolve_scenario_path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"scenario YAML must be a mapping: {p}")

    meta_raw = _as_dict(raw.get("meta"))
    tags = [str(x) for x in (meta_raw.get("tags") or [])]
    risk = str(meta_raw.get("risk") or "read")
    if risk not in ("read", "write", "destructive"):
        risk = "read"
    title = str(meta_raw.get("title") or p.stem)
    meta = Meta(
        id=str(meta_raw.get("id") or slugify_id(title)),
        title=title,
        tags=tags,
        risk=risk,  # type: ignore[arg-type]
        description=str(meta_raw.get("description") or ""),
    )
    run_raw = _as_dict(raw.get("run"))
    run = RunPolicy(
        repeats=int(run_raw.get("repeats") or 1),
        pass_threshold=run_raw.get("pass_threshold"),
        llm=str(run_raw.get("llm") or "mock"),
        model=str(run_raw.get("model") or ""),
        timeout_s=float(run_raw.get("timeout_s") or 120.0),
    )
    return ScenarioCase(
        meta=meta,
        setup=_parse_setup(raw.get("setup")),
        script=_parse_script(raw.get("script")),
        expect=_parse_expect(raw.get("expect")),
        run=run,
    )



def match_trajectory(
    tools: list[dict],
    expect: ExpectTrajectory,
) -> list[str]:
    """Return list of hard-fail reasons (empty = pass)."""
    names: list[str] = []
    for ev in tools:
        n = str(ev.get("name") or "").strip()
        if n:
            names.append(n)
    reasons: list[str] = []
    for req in expect.required_tools:
        if req not in names:
            reasons.append(f"missing required tool {req!r}; saw {names}")
    for bad in expect.forbidden_tools:
        if bad in names:
            reasons.append(f"forbidden tool called: {bad!r}")
    if expect.order:
        pos = 0
        for want in expect.order:
            try:
                idx = names.index(want, pos)
            except ValueError:
                reasons.append(
                    f"order: {want!r} not after index {pos} in {names}"
                )
                break
            pos = idx + 1
    return reasons



def harvest_tools_from_history(session_id: str) -> list[dict]:
    """Read OpenSearch history (incl. tool rows) → tool events for ScenarioTrace."""
    from harness.session import get_harness_session

    msgs, _ = get_harness_session().list_history(
        session_id, limit=500, offset=0, visible_only=False
    )
    out: list[dict] = []
    seen: set[str] = set()
    for m in msgs:
        role = str(getattr(m, "role", "") or "")
        if role == "assistant":
            raw = getattr(m, "tool_calls_json", "") or ""
            if not raw:
                continue
            try:
                calls = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(calls, list):
                continue
            for tc in calls:
                if not isinstance(tc, dict):
                    continue
                name = str(tc.get("name") or "").strip()
                if not name:
                    continue
                tid = str(tc.get("id") or "")
                key = f"assistant:{tid}:{name}"
                if key in seen:
                    continue
                seen.add(key)
                args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                out.append({"name": name, "args": args, "id": tid, "source": "history"})
        elif role == "tool":
            name = str(getattr(m, "tool_name", "") or "").strip()
            if not name:
                continue
            tid = str(getattr(m, "tool_call_id", "") or "")
            key = f"tool:{tid}:{name}"
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "name": name,
                    "args": {},
                    "id": tid,
                    "source": "history_tool_result",
                    "content": str(getattr(m, "content", "") or "")[:500],
                }
            )
    return out

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "traces"
