# Agent harness — class diagram

Main types in `agent/harness` and how they collaborate on a turn.

```mermaid
classDiagram
    direction TB

    class TurnService {
        -HistoryRepository _history
        -LongTermMemoryRepository _ltm
        -CheckpointRepository _checkpoint
        -SupportAgentGraph _graph
        -LtmUpdateWorker _ltm_worker
        -HistoryPersistWorker _history_worker
        -CheckpointPersistWorker _checkpoint_worker
        +ensure_ready()
        +list_history(session_id) list
        +handle(text, session_id, user_id, ...) tuple
    }

    class SupportAgentGraph {
        -ContextManager _context
        -OpenRouterChatFactory _llm_factory
        -list _tools
        +ensure_ready()
        +run(session_id, user_text) tuple
    }

    class ContextManager {
        -HistoryRepository _history
        -SessionMemoryRepository _memory
        -LongTermMemoryRepository _ltm
        -CheckpointRepository _checkpoint
        +build(session_id, user_text) dict
        +to_llm_messages(state) list
    }

    class AgentState {
        <<TypedDict>>
        +str session_id
        +str user_text
        +str reply
        +str system
        +str user_md
        +str agent_md
        +str ltm
        +str start_turns
        +str compressed
        +str middle_turns
        +str tail_turns
        +str datetime_line
        +bool was_compressed
        +list messages
    }

    class OpenRouterChatFactory {
        +create(tools) ChatOpenAI
        +create_judge() ChatOpenAI
    }

    class HistoryRepository {
        <<abstract>>
        +append(...)* HistoryMessage
        +list_session()* list
        +search_session()* list
        +get_by_id()* HistoryMessage
    }

    class OpenSearchHistoryRepository
    class HistoryMessage {
        <<dataclass>>
        +str role
        +str content
        +str turn_id
        +str tool_name
        +str tool_call_id
        +str tool_calls_json
    }

    class CheckpointRepository {
        <<abstract>>
        +append(session_id, snapshot)* str
        +get_latest(session_id)* dict
    }

    class OpenSearchCheckpointRepository

    class SessionMemoryRepository {
        <<abstract>>
    }
    class FileSessionMemoryRepository

    class LongTermMemoryRepository {
        <<abstract>>
        +fetch(session_id, query, user_id)* str
        +remember(session_id, messages, user_id)*
    }
    class Mem0LongTermMemoryRepository

    class LtmUpdateWorker
    class HistoryPersistWorker
    class CheckpointPersistWorker

    class LiveTtsBridge {
        +feed(delta)
        +flush()
        +cancel()
    }

    TurnService --> SupportAgentGraph
    TurnService --> HistoryPersistWorker
    TurnService --> CheckpointPersistWorker
    TurnService --> LtmUpdateWorker
    HistoryPersistWorker --> HistoryRepository
    CheckpointPersistWorker --> CheckpointRepository
    LtmUpdateWorker --> LongTermMemoryRepository

    SupportAgentGraph --> ContextManager
    SupportAgentGraph --> OpenRouterChatFactory
    SupportAgentGraph --> LiveTtsBridge
    SupportAgentGraph ..> AgentState

    ContextManager --> HistoryRepository
    ContextManager --> SessionMemoryRepository
    ContextManager --> LongTermMemoryRepository
    ContextManager --> CheckpointRepository

    OpenSearchHistoryRepository --|> HistoryRepository
    OpenSearchCheckpointRepository --|> CheckpointRepository
    FileSessionMemoryRepository --|> SessionMemoryRepository
    Mem0LongTermMemoryRepository --|> LongTermMemoryRepository
```

## Collaboration (one turn)

```mermaid
sequenceDiagram
    participant Nest as Nest WS
    participant TS as TurnService
    participant G as SupportAgentGraph
    participant CM as ContextManager
    participant H as HistoryRepo
    participant MCP as Nest MCP
    participant HW as HistoryWorker
    participant CW as CheckpointWorker
    participant LW as LtmWorker

    Nest->>TS: handle(text, session_id, user_id)
    TS->>G: run(session_id, user_text)
    G->>CM: build once (F0–F6)
    CM->>H: list_session
    Note over CM: LTM fetch uses Nest user_id
    loop agent ↔ tools
        G->>G: stream LLM + TTS
        opt MCP
            G->>MCP: list_mcp_tools / call_mcp_tool
        end
    end
    G-->>TS: reply, state
    TS->>HW: enqueue history rows (user/tools/assistant)
    TS->>CW: enqueue checkpoint append
    TS->>LW: enqueue mem0 remember(user_id)
    TS-->>Nest: reply (+ already streamed audio)
```

## Storage backends

| Concern | Abstraction | Default | Backend |
|---------|-------------|---------|---------|
| Turn history | `HistoryRepository` | OpenSearch | `supersupport_history` (tool fields + refs) |
| Checkpoints | `CheckpointRepository` | OpenSearch | `supersupport_checkpoints` (append-only) |
| Session notes | `SessionMemoryRepository` | Files | `USER.md` per `user_id`, `AGENT.md` per session |
| Long-term memory | `LongTermMemoryRepository` | mem0 | OpenSearch vectors + local SQLite **history log only** |
| Intro calls | Nest Prisma | Postgres | `intro_calls` (REST + MCP) |
| Chat / TTS / STT | — | OpenRouter | Models from env |

## Observability

- One Langfuse trace per turn (`langfuse_turn`).
- Callbacks flush **async after each LLM/tool event** so the UI updates mid-turn; console logs `[langfuse] llm_*` / `tool_*`.
- See [context-floors.md](./context-floors.md), [voice-streaming.md](./voice-streaming.md), [mcp-intro-calls.md](./mcp-intro-calls.md).
