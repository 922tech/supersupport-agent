# Agent harness — class diagram

Overview of the main types in `agent/harness` and how they collaborate on a turn.

```mermaid
classDiagram
    direction TB

    %% ── Entry / orchestration ──────────────────────────────────────────
    class TurnService {
        -HistoryRepository _history
        -LongTermMemoryRepository _ltm
        -SupportAgentGraph _graph
        -LtmUpdateWorker _ltm_worker
        -Settings _settings
        -int _uninterrupted_streak
        +ensure_ready()
        +list_history(session_id) list
        +handle(text, session_id, interrupted, on_status) tuple
    }

    class SupportAgentGraph {
        -HistoryRepository _history
        -SessionMemoryRepository _memory
        -LongTermMemoryRepository _ltm
        -ContextManager _context
        -OpenRouterChatFactory _llm_factory
        -AnswerJudge _judge
        +ensure_ready()
        +run(session_id, user_text) str
    }

    class ContextManager {
        -HistoryRepository _history
        -SessionMemoryRepository _memory
        -LongTermMemoryRepository _ltm
        -Settings _settings
        +build(session_id, user_text) dict
        +to_llm_messages(state) list
    }

    class AgentState {
        <<TypedDict>>
        +str session_id
        +str user_text
        +str reply
        +str judge_feedback
        +str previous_draft
        +str system
        +str user_md
        +str agent_md
        +str ltm
        +str start_turns
        +str compressed
        +str middle_turns
        +str tail_turns
        +str datetime_line
        +list messages
    }

    %% ── LLM / judge ────────────────────────────────────────────────────
    class OpenRouterChatFactory {
        -Settings _settings
        +create(tools) ChatOpenAI
        +create_judge() ChatOpenAI
    }

    class AnswerJudge {
        -OpenRouterChatFactory _factory
        +evaluate(user_text, draft_reply, config) JudgeVerdict
    }

    class JudgeVerdict {
        <<Pydantic>>
        +bool approved
        +str reason
        +list~str~ improvements
    }

    class OpenRouterEmbedder {
        -Settings _settings
        +embed(text) list~float~
    }

    %% ── History ────────────────────────────────────────────────────────
    class HistoryRepository {
        <<abstract>>
        +ensure_ready()*
        +append(session_id, role, content)* HistoryMessage
        +list_session(session_id)* list
        +next_turn_index(session_id)* int
        +search_session(session_id, query)* list
    }

    class OpenSearchHistoryRepository {
        -Settings _settings
        -OpenSearch _client
        +ensure_ready()
        +append(session_id, role, content) HistoryMessage
        +list_session(session_id) list
        +search_session(session_id, query) list
    }

    class HistoryMessage {
        <<dataclass>>
        +str session_id
        +int turn_index
        +str role
        +str content
        +str turn_id
        +str created_at
    }

    %% ── Session memory (USER.md / AGENT.md) ────────────────────────────
    class SessionMemoryRepository {
        <<abstract>>
        +read(session_id, target)* str
        +write(session_id, target, content)*
    }

    class FileSessionMemoryRepository {
        -Settings _settings
        +read(session_id, target) str
        +write(session_id, target, content)
    }

    %% ── Long-term memory (mem0) ────────────────────────────────────────
    class LongTermMemoryRepository {
        <<abstract>>
        +ensure_ready()
        +fetch(session_id, query)* str
        +remember(session_id, messages)*
    }

    class Mem0LongTermMemoryRepository {
        -Settings _settings
        -Memory _memory
        +ensure_ready()
        +fetch(session_id, query) str
        +remember(session_id, messages)
    }

    class LtmJob {
        <<dataclass>>
        +str user_id
        +str session_id
        +list messages
    }

    class LtmUpdateWorker {
        -LongTermMemoryRepository _ltm
        -Queue _q
        +start()
        +enqueue(job)
    }

    %% ── Config / utilities ─────────────────────────────────────────────
    class Settings {
        <<dataclass>>
        +str openrouter_api_key
        +str openrouter_model
        +str openrouter_judge_model
        +str openrouter_base_url
        +str openrouter_embedding_model
        +int embedding_dims
        +str http_proxy
        +str opensearch_host
        +int opensearch_port
        +str opensearch_history_index
        +str opensearch_mem0_index
        +str opensearch_kb_index
        +Path session_data_dir
        +int ltm_every_n_turns
        +int judge_max_rounds
        +from_env()$ Settings
    }

    class TokenBudget {
        <<utility>>
        +estimate(text)$ int
        +truncate_to(text, max_tokens)$ str
    }

    %% ── Relationships ──────────────────────────────────────────────────
    TurnService --> SupportAgentGraph : runs
    TurnService --> HistoryRepository : appends / lists
    TurnService --> LongTermMemoryRepository : owns
    TurnService --> LtmUpdateWorker : enqueues remember
    LtmUpdateWorker --> LongTermMemoryRepository : remember()
    LtmUpdateWorker ..> LtmJob : queues

    SupportAgentGraph --> ContextManager : builds context
    SupportAgentGraph --> HistoryRepository
    SupportAgentGraph --> SessionMemoryRepository
    SupportAgentGraph --> LongTermMemoryRepository
    SupportAgentGraph --> OpenRouterChatFactory : agent LLM
    SupportAgentGraph --> AnswerJudge : end-of-turn check
    SupportAgentGraph ..> AgentState : LangGraph state

    ContextManager --> HistoryRepository
    ContextManager --> SessionMemoryRepository
    ContextManager --> LongTermMemoryRepository : fetch()
    ContextManager --> Settings
    ContextManager ..> TokenBudget : budgets modules
    ContextManager ..> AgentState : fills modules

    AnswerJudge --> OpenRouterChatFactory : create_judge()
    AnswerJudge ..> JudgeVerdict : structured output

    OpenRouterChatFactory --> Settings
    OpenRouterEmbedder --> Settings

    OpenSearchHistoryRepository --|> HistoryRepository
    OpenSearchHistoryRepository --> Settings
    OpenSearchHistoryRepository ..> HistoryMessage : produces

    FileSessionMemoryRepository --|> SessionMemoryRepository
    FileSessionMemoryRepository --> Settings

    Mem0LongTermMemoryRepository --|> LongTermMemoryRepository
    Mem0LongTermMemoryRepository --> Settings
```

## Collaboration (one turn)

```mermaid
sequenceDiagram
    participant API as FastAPI / Nest
    participant TS as TurnService
    participant G as SupportAgentGraph
    participant CM as ContextManager
    participant H as HistoryRepository
    participant SM as SessionMemoryRepository
    participant LTM as LongTermMemoryRepository
    participant J as AnswerJudge
    participant W as LtmUpdateWorker

    API->>TS: handle(text, session_id)
    TS->>G: run(session_id, user_text)
    G->>CM: build(session_id, user_text)
    CM->>H: list_session
    CM->>SM: read(user/agent)
    CM->>LTM: fetch(session_id, query)
    CM-->>G: AgentState modules
    loop agent ↔ tools
        G->>G: LLM (+ tools)
    end
    G->>J: evaluate(draft)
    alt rejected
        G->>G: revise draft
    end
    G-->>TS: reply
    TS->>H: append user + assistant
    TS->>W: enqueue(LtmJob) every N turns
    W->>LTM: remember(messages)
    TS-->>API: reply, session_id
```

## Storage backends

| Concern | Abstraction | Default impl | Backend |
|---------|-------------|--------------|---------|
| Turn history | `HistoryRepository` | `OpenSearchHistoryRepository` | OpenSearch `supersupport_history` |
| Session notes | `SessionMemoryRepository` | `FileSessionMemoryRepository` | `data/sessions/{id}/USER.md`, `AGENT.md` |
| Long-term memory | `LongTermMemoryRepository` | `Mem0LongTermMemoryRepository` | OpenSearch `mem0_memories` + local SQLite history |
| Embeddings (harness) | — | `OpenRouterEmbedder` | OpenRouter |
| Chat / judge | — | `OpenRouterChatFactory` | OpenRouter (models from `Settings`) |
