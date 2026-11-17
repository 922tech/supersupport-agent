# Agent harness — class diagram

Main types in `agent/harness` / `agent/api` / `agent/livekit_agent` and how they collaborate on a turn.

```mermaid
classDiagram
    direction TB

    class TurnService {
        -HarnessSession _session
        -SupportAgentGraph _graph
        +ensure_ready()
        +handle(text, session_id, mcp_tools, mcp_credentials, ...) TurnResult
        +resume(session_id, confirmation_id, mcp_credentials, ...) TurnResult
    }

    class HarnessSession {
        +HistoryRepository history
        +CheckpointRepository checkpoint
        +SessionMemoryRepository memory
        +LongTermMemoryRepository ltm
        +create_session(system_prompt, mcp_servers) SessionConfig
        +get_mcp_servers(session_id) dict
        +begin_confirmation(...) str
        +commit_turn(...)
        +invoke_tool(name, args, turn_scope)
    }

    class SessionConfig {
        +str session_id
        +str system_prompt
        +dict mcp_servers
    }

    class TurnScope {
        <<frozen>>
        +str session_id
        +str user_id
        +ApprovalMode approval_mode
        +dict mcp_tools
        +dict mcp_headers
        +dict mcp_servers
        +allows_mcp_tool(server, tool) bool
    }

    class McpClient {
        +resolve(server) str
        +list_tools(server) list
        +call_tool(server, tool, args) str
        +classify_tool(server, tool) ToolCategory
    }

    class Cipher {
        <<abstract>>
        +encrypt(bytes)* bytes
        +decrypt(bytes)* bytes
    }

    class X25519SealedBoxCipher {
        +from_alias(alias) X25519SealedBoxCipher
        +encrypt_json(headers) str
        +decrypt_json(b64) dict
    }

    class SupportAgentGraph {
        -ContextManager _context
        +run(session_id, user_text) tuple
        +continue_after_tool_result(...) tuple
    }

    class ContextManager {
        +build(session_id, user_text) dict
        +to_llm_messages(state) list
        +to_voice_instructions(...) str
    }

    class AgentState {
        <<TypedDict>>
        +floors F0..F6
        +dict mcp_tools
        +bool mcp_auth
        +str status
        +dict pending
        +str messages_json
    }

    class HistoryPersistWorker
    class CheckpointPersistWorker
    class LtmUpdateWorker

    TurnService --> HarnessSession
    TurnService --> SupportAgentGraph
    TurnService ..> TurnScope : bind_turn_scope
    TurnService ..> X25519SealedBoxCipher : decrypt per turn/resume
    HarnessSession --> SessionConfig : disk config.json
    HarnessSession --> HistoryPersistWorker
    HarnessSession --> CheckpointPersistWorker
    HarnessSession --> LtmUpdateWorker
    SupportAgentGraph --> ContextManager
    SupportAgentGraph ..> AgentState
    McpClient ..> TurnScope : servers + headers
    X25519SealedBoxCipher --|> Cipher
```

## Collaboration (text turn + HITL)

```mermaid
sequenceDiagram
    participant Nest as Nest / Client
    participant API as FastAPI
    participant TS as TurnService
    participant Scope as TurnScope
    participant G as SupportAgentGraph
    participant MCP as McpClient
    participant CP as Checkpoint

    Nest->>API: POST /v1/sessions {system_prompt, mcp_servers}
    Note over API: Persist SessionConfig (no secrets)

    Nest->>API: POST /v1/turn/stream {text, mcp_tools, mcp_key_alias, mcp_credentials}
    API->>TS: handle(...)
    TS->>TS: decrypt sealed creds → headers (RAM)
    TS->>Scope: bind servers + tools + headers
    TS->>G: run(session_id, user_text)
    alt read tool or approval_mode=auto
        G->>MCP: call_tool
        G-->>TS: reply complete
        TS->>CP: enqueue complete (mcp_tools, mcp_auth only)
    else write/destructive under confirm
        G-->>TS: awaiting_confirmation
        TS->>CP: sync append pause (no headers/creds)
        TS-->>Nest: confirmation_required + paused
        Nest->>API: POST /v1/turn/resume {decision, mcp_credentials}
        Note over TS: Re-decrypt creds; tools from checkpoint; servers from session
        TS->>MCP: call_tool (on approve)
        TS->>G: continue_after_tool_result
        TS-->>Nest: final
    end
```

## LiveKit V2V handshake

```mermaid
sequenceDiagram
    participant Nest as Nest
    participant LK as LiveKit Room
    participant W as livekit_agent
    participant UD as AgentSession.userdata
    participant Scope as TurnScope

    Nest->>LK: dispatch job metadata JSON
    Note over Nest,LK: session_id, mcp_servers?, mcp_tools,<br/>mcp_key_alias, mcp_credentials (sealed)
    LK->>W: entrypoint connect
    W->>W: decrypt creds once
    W->>UD: mcp_servers, mcp_tools, mcp_headers, system_prompt
    Note over UD: Ciphertext discarded; headers RAM-only for call lifetime
    loop each tool call / user turn
        W->>Scope: from userdata (no re-decrypt)
        W->>W: invoke_tool(turn_scope)
    end
    W->>UD: clear mcp_headers on session close
```

## Storage backends

| Concern | Abstraction | Default | Backend |
|---------|-------------|---------|---------|
| Session bootstrap | `SessionConfig` | OpenSearch append-only | `supersupport_sessions` (prompt + MCP name→URL; no secrets) |
| Turn history | `HistoryRepository` | OpenSearch | `supersupport_history` |
| Checkpoints | `CheckpointRepository` | OpenSearch | `supersupport_checkpoints` (append-only; **no MCP secrets**) |
| Session notes | `SessionMemoryRepository` | OpenSearch append-only | `supersupport_session_memory` (USER by user_id, AGENT by session_id) |
| Long-term memory | `LongTermMemoryRepository` | mem0 | OpenSearch vectors + SQLite history log |
| MCP credentials | X25519 sealed box | Keyring PEM | `MCP_KEYS_DIR/{alias}.pem` — decrypt per HTTP turn; once into LiveKit userdata |
| Intro calls | Nest Prisma | Postgres | via MCP Streamable HTTP |
| Chat / TTS / STT | — | OpenRouter / OpenAI Realtime | Models from env |

## Observability

- One Langfuse trace per text turn (`langfuse_turn`).
- See [context-floors.md](./context-floors.md), [voice-streaming.md](./voice-streaming.md), [hitl-mcp-confirmations.md](./hitl-mcp-confirmations.md), [livekit-agents-design.md](./livekit-agents-design.md).
