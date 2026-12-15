# Agent harness graph

`SupportAgentGraph` (`agent/harness/graph.py`) compiles **two** LangGraph apps at init / tool reload. Each turn picks one via `_app_for_turn()`:

| Compiled app | When selected |
|---|---|
| `_app` (`post_draft=False`) | default — `bridges.post_draft` inactive |
| `_app_bridge` (`post_draft=True`) | `scope.bridges.post_draft.is_active()` |

Legacy in-graph judge / no-tools fallback remains disabled; post-draft external canvas is the revise path.

---

## Graph A — default (`_app`)

Same shape as before: no bridge node.

```mermaid
flowchart TD
    START([START]) --> agent

    agent[agent<br/>F0–F6 + LLM stream]

    agent -->|tool_calls| tools[tools]
    agent -->|no tool_calls| END([END])

    tools -->|status awaiting_confirmation| END
    tools -->|else| agent
```

Routing (code): `_route` → `tools` | `end`; `_route_after_tools` → `end` if HITL pause else `agent`.

---

## Graph B — post-draft bridge (`_app_bridge`)

Compile-time adds `bridge` between draft and END. Reject loops back to `agent` until approve / `max_feedback_calls` / error-as-approve.

```mermaid
flowchart TD
    START([START]) --> agent

    agent[agent<br/>F0–F6 + LLM stream]

    agent -->|tool_calls| tools[tools]
    agent -->|no tool_calls| bridge[bridge<br/>canvas jit_run]

    tools -->|status awaiting_confirmation| END([END])
    tools -->|else| agent

    bridge -->|approved / max_feedback_calls / error| END
    bridge -->|reject + bridge_continue| agent
```

Routing (code):

- `_route_with_bridge` → `tools` | `bridge` | `end` (empty msgs)
- `_route_after_bridge` → `agent` if `bridge_continue` else `end`
- `_route_after_tools` → unchanged (HITL → `end`, else `agent`)

Bridge final: events → `emit_status` only; structured final drives approve/reject. Agent-visible reject text uses System “revision notes” (no “judge” wording).

Binding field `execution`: `jit` (foreground SSE) or `workflow_run` (background Conductor + wait). Configurable per pre_turn / post_draft on session/turn/profile.

---

## Turn wrapper (outside the graph)

Pre-turn canvas is **not** a graph node (planned: hook before `graph.run`). Selection of A vs B is compile-time pick, not a runtime node.

```mermaid
flowchart TD
    T[TurnService.handle] --> S[resolve scope<br/>bridges / hooks_enabled / max_llm_calls]
    S --> H{hooks_enabled?}
    H -->|yes| BH[before_turn hooks]
    H -->|no| P
    BH --> P{pre_turn active?<br/>planned}
    P -->|yes| PT[pre_turn bridge<br/>not a revise loop]
    P -->|no| G
    PT -->|abort_turn + reject| R[safe reply / skip graph]
    PT -->|continue| G
    G{post_draft active?} -->|no| GA[invoke Graph A _app]
    G -->|yes| GB[invoke Graph B _app_bridge]
    GA --> C[commit_turn / HITL pause]
    GB --> C
    R --> C2[commit policy if any]
```

---

## Core tools (always bound — F2)

| Tool | What it does |
|------|----------------|
| `retrieve_kb` | Search product KB |
| `list_pages` | List KB page names + descriptions |
| `search_session` | Full-text / `ref=` lookup in session history |
| `memory_edit` | Append/patch `USER.md` or `AGENT.md` |
| `list_mcp_tools` | Discover tools on a named MCP server |
| `call_mcp_tool` | Invoke an MCP tool (`arguments_json` object string) |

```mermaid
flowchart LR
    tools[tools node] --- retrieve_kb
    tools --- list_pages
    tools --- search_session
    tools --- memory_edit
    tools --- list_mcp_tools
    tools --- call_mcp_tool
```

MCP business tools (e.g. intro-call CRUD) are **not** bound directly — see [mcp-intro-calls.md](./mcp-intro-calls.md).

## Flow

1. `START` → `agent`: build context **once** (F0–F6), stream LLM + sentence TTS.
2. Tool calls → status line + cancel TTS → `tools` → back to `agent` with **same** F0–F6 prefix + full in-turn tool messages.
3. Default graph: final answer → flush TTS → `END`.
4. Bridge graph: final draft → `bridge` → approve/`max_feedback_calls` → `END`, or reject → `agent` again.
5. `TurnService` outboxes history (incl. tool rows), **checkpoint**, and LTM — reply path does not wait.
6. Mid-turn: running checkpoints store the tool trail in `messages_json` (not history). History flushes at `commit_turn`.

## Checkpoints (OpenSearch)

After each successful turn, `CheckpointPersistWorker` appends a snapshot to OpenSearch index `supersupport_checkpoints` (`OPENSEARCH_CHECKPOINT_INDEX`). Writes are append-only (multiversion); context build reads the latest via `get_latest` (sort `turn_index` / `updated_at` desc). Each doc includes floor dumps (`system`, `user_md`, `agent_md`, `ltm`, turn windows), `was_compressed`, `user_text`, and `reply`. Mid-turn `running` docs also carry `messages_json` + `tool_rounds`.

History, session notes, and LTM details: [history-and-memory.md](./history-and-memory.md). Context message layout: [context-floors.md](./context-floors.md). Bridge remaining work: [plans/bridge-remaining-impl-notes.md](./plans/bridge-remaining-impl-notes.md).
