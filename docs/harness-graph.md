# Agent harness graph

`SupportAgentGraph` (`agent/harness/graph.py`) — single ReAct loop. Judge / no-tools fallback is currently disabled.

```mermaid
flowchart TD
    START([START]) --> agent

    agent[agent<br/>F0–F6 context + LLM stream]

    agent -->|has tool_calls| tools[tools]
    agent -->|final answer| END([END])

    tools --> agent

    tools --- retrieve_kb
    tools --- list_pages
    tools --- search_session
    tools --- memory_edit
    tools --- list_mcp_tools
    tools --- call_mcp_tool

    retrieve_kb[retrieve_kb]
    list_pages[list_pages]
    search_session[search_session]
    memory_edit[memory_edit]
    list_mcp_tools[list_mcp_tools]
    call_mcp_tool[call_mcp_tool]
```

## Core tools (always bound — F2)

| Tool | What it does |
|------|----------------|
| `retrieve_kb` | Search product KB |
| `list_pages` | List KB page names + descriptions |
| `search_session` | Full-text / `ref=` lookup in session history |
| `memory_edit` | Append/patch `USER.md` or `AGENT.md` |
| `list_mcp_tools` | Discover tools on a named MCP server |
| `call_mcp_tool` | Invoke an MCP tool (`arguments_json` object string) |

MCP business tools (e.g. intro-call CRUD) are **not** bound directly — see [mcp-intro-calls.md](./mcp-intro-calls.md).

## Flow

1. `START` → `agent`: build context **once** (F0–F6), stream LLM + sentence TTS.
2. Tool calls → status line + cancel TTS → `tools` → back to `agent` with **same** F0–F6 prefix + full in-turn tool messages.
3. Final answer → flush TTS → `END`.
4. `TurnService` outboxes history (incl. tool rows), **checkpoint**, and LTM — reply path does not wait.

## Checkpoints (OpenSearch)

After each successful turn, `CheckpointPersistWorker` appends a snapshot to OpenSearch index `supersupport_checkpoints` (`OPENSEARCH_CHECKPOINT_INDEX`). Writes are append-only (multiversion); context build reads the latest via `get_latest` (sort `turn_index` / `updated_at` desc). Each doc includes floor dumps (`system`, `user_md`, `agent_md`, `ltm`, turn windows), `was_compressed`, `user_text`, and `reply`.

History, session notes, and LTM details: [history-and-memory.md](./history-and-memory.md). Context message layout: [context-floors.md](./context-floors.md).
