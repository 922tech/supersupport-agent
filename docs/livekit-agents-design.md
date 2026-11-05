# SuperSupport: LiveKit live + LangGraph non-live

## Split

| Mode | Runtime | Reuse from harness |
|------|---------|-------------------|
| **Live V2V** | [LiveKit Agents](https://github.com/livekit/agents) worker | tools, ContextManager, memory, history/LTM outbox |
| **Non-live** (PTT / text / sentence TTS) | LangGraph `/v1/turn` | unchanged |
| **Nest** | CRUD, JWT, sessions, intro-calls, thin proxies | no agent brain |

Event source for live context/history/LTM: **LiveKit agent hooks/events** (not Nest).

---

## MCP handshake → worker userdata

Job / room / participant metadata (JSON) may include:

| Field | Role |
|-------|------|
| `session_id` / `user_id` / `approval_mode` | Turn identity + HITL mode |
| `system_prompt` | F0 override (else session config) |
| `mcp_servers` | `{name: http(s) URL}` (else session config) |
| `mcp_tools` | Call-lifetime allowlist (`"all"` \| `{server: …}`) |
| `mcp_key_alias` + `mcp_credentials` | X25519 sealed headers — **decrypt once** into `userdata["mcp_headers"]` |

Ciphertext is not retained. Tool calls build `TurnScope` from userdata (no per-utterance decrypt). Headers cleared on session close. See [harness-class-diagram.md](./harness-class-diagram.md).

## System diagram

```mermaid
flowchart TB
  subgraph Client
    UI[Panel React]
  end

  subgraph Nest["Nest BFF — CRUD / auth only"]
    AUTH[JWT + sessions]
    INTRO[intro-calls]
    PROXY_TURN["proxy /v1/turn*"]
    PROXY_ROOM["create/join room token"]
  end

  subgraph LiveKitCloud["LiveKit"]
    ROOM[Room — audio tracks]
  end

  subgraph Worker["Harness LiveKit Agent worker"]
    AS[AgentSession]
    AG[SuperSupport Agent]
    HOOKS["hooks: on_enter / on_user_turn_completed / tool + turn events"]
    CTX[ContextManager]
    TOOLS[CORE_TOOLS invoke]
    HIST[HistoryPersistWorker outbox]
    LTM[LtmUpdateWorker outbox]
    LLM["LLM or Realtime model node"]
    STT[STT/VAD]
    TTS[TTS]
  end

  subgraph NonLive["Harness FastAPI — non-live"]
    TURN["/v1/turn + /v1/turn/stream"]
    GRAPH[SupportAgentGraph LangGraph]
    LTTS[LiveTtsBridge sentence TTS]
  end

  UI --> AUTH
  UI -->|PTT / text| PROXY_TURN --> TURN --> GRAPH
  GRAPH --> LTTS
  GRAPH --> TOOLS
  GRAPH --> HIST

  UI -->|live| PROXY_ROOM --> ROOM
  ROOM <-->|WebRTC audio| AS
  AS --> AG
  AG --> HOOKS
  HOOKS -->|build/refresh context| CTX
  HOOKS -->|turn finished / interrupt| HIST
  HOOKS -->|optional| LTM
  AG --> STT --> LLM
  LLM -->|tool_calls| TOOLS
  TOOLS -->|results| LLM
  LLM --> TTS --> AS
```

---

## Live turn path (Happy)

```mermaid
sequenceDiagram
  participant U as User
  participant R as Room
  participant A as LiveKit Agent
  participant C as ContextManager
  participant T as Tools
  participant H as History outbox

  U->>R: join + speak
  R->>A: audio
  Note over A: on_enter — optional greet
  A->>A: STT / turn detect
  Note over A: on_user_turn_completed
  A->>C: build / refresh context → chat_ctx
  A->>A: LLM (may emit tool_calls)
  loop tools
    A->>T: invoke (session/user bound)
    T-->>A: result
  end
  A->>A: TTS speak
  Note over A: turn finished (no tools + reply done / not interrupted)
  A->>H: enqueue HistoryJob
```

---

## Hook → harness mapping

```mermaid
flowchart LR
  subgraph LiveKit hooks / events
    E1[on_enter]
    E2[on_user_turn_completed]
    E3[tool execution events]
    E4[user/agent state + interrupt]
    E5[turn / reply complete]
  end

  subgraph Harness reuse
    C[ContextManager.build → instructions / chat_ctx]
    T[tool_api.invoke_tool]
    H[HistoryPersistWorker]
    L[LtmUpdateWorker]
  end

  E1 --> C
  E2 --> C
  E3 --> T
  E4 -->|interrupted: partial discard rules| H
  E5 -->|commit user + tools + assistant| H
  E5 --> L
```

---

## Pipeline nodes (LiveKit)

Prefer **STT → LLM → TTS** pipeline (tools on `llm_node`) unless you later swap in a realtime-model plugin.

```text
audio → stt_node → on_user_turn_completed (context inject)
      → llm_node (tool_calls ↔ harness tools)
      → tts_node → room audio
```

Optional later: realtime-model path + `realtime_audio_output_node` only.

---

## Non-live stays LangGraph

```text
Panel → Nest → /v1/turn[/stream] → SupportAgentGraph → tools / history / LiveTtsBridge
```

Same repos/tools/outbox as live; different orchestrator and events.

---

## Nest responsibility (thin)

- JWT, Prisma sessions, intro-calls  
- Issue LiveKit room tokens for live UI  
- Proxy `/v1/turn*` for PTT/text  
- **No** tool execution, context build, or history writes for live  

---

## Turn finish (live) — keep simple

**Commit when:** user turn complete ∧ agent reply complete ∧ tool calls drained ∧ not interrupted.  
**On interrupt:** do not commit incomplete assistant; optional user-only row; memory tool side-effects that already ran stay.

---

## Build order

1. LiveKit worker skeleton + room token from Nest  
2. Wire `on_user_turn_completed` → ContextManager  
3. Register CORE_TOOLS on Agent; invoke via harness  
4. History outbox on turn complete / interrupt  
5. Keep `/v1/turn` LangGraph path untouched  

---

## Local run (implemented)

| Piece | How |
|-------|-----|
| LiveKit server | `docker run -d --name supersupport-livekit -p 7880:7880 -p 7881:7881 -p 7882:7882/udp livekit/livekit-server --dev --bind 0.0.0.0` (keys: `devkey` / `secret`) |
| Agent worker | `agent/livekit_agent/run.sh` (uses `.venv`; clears HTTP_PROXY for agent WS) |
| Nest | `POST /live/room-token` → `{ url, token, roomName, agentName }` |
| Frontend | Live mode → LiveKit room via `livekit-client` |

Env (agent + Nest): `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `LIVEKIT_AGENT_NAME=supersupport`.

