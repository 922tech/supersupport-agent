# SuperSupport docs

| Doc | Topic |
|-----|--------|
| [harness-class-diagram.md](./harness-class-diagram.md) | Harness types, outbox workers, storage |
| [harness-graph.md](./harness-graph.md) | LangGraph ReAct loop + core / MCP tools |
| [bridge-azm-contract.md](./bridge-azm-contract.md) | Bridge hooks I/O + AzmAgentClient / ragflow_sdk |
| [history-and-memory.md](./history-and-memory.md) | History, checkpoints, session notes, LTM |
| [context-floors.md](./context-floors.md) | Prefix-cache-friendly F0–F6 assembly |
| [voice-streaming.md](./voice-streaming.md) | Panel ↔ Nest ↔ harness audio/text streams |
| [mcp-intro-calls.md](./mcp-intro-calls.md) | Intro-call MCP server + meta-tools |
| [hitl-mcp-confirmations.md](./hitl-mcp-confirmations.md) | MCP write confirm / resume |
| [plan-attachments-memory-os.md](./plan-attachments-memory-os.md) | Attachments + OS memory / no local data (plan) |
| [livekit-agents-design.md](./livekit-agents-design.md) | LiveKit V2V worker + handshake |

Related: `tasks.md`, `agent/harness/README.md`, root `README.md`.

## Live path (current)

Live voice is **LiveKit only** (Nest `POST /live/room-token` + `livekit_agent` worker with OpenAI RealtimeModel). The old browser WebRTC `/v1/live/*` + `LiveVoiceService` path is removed.

Session context for live uses the same floors as `/v1/turn`: `ContextManager.to_voice_instructions` → `build` → `to_llm_messages` → string flatten. Blocking IO (context fetch, TTS prefetch) shares `get_io_executor()` from `harness.config` (`HARNESS_IO_WORKERS`, default 4).
