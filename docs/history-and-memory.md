# History and memory

How the harness persists turn history, checkpoints, session notes, and long-term memory. Writes after a successful turn are **outboxed** (daemon workers) so the reply / TTS path is not blocked.

## Storage map

| Concern | Repo | Backend | Index / path | Env |
|---------|------|---------|--------------|-----|
| Turn history | `OpenSearchHistoryRepository` | OpenSearch | `supersupport_history` | `OPENSEARCH_HISTORY_INDEX` |
| Checkpoints | `OpenSearchCheckpointRepository` | OpenSearch | `supersupport_checkpoints` | `OPENSEARCH_CHECKPOINT_INDEX` |
| Session notes | `FileSessionMemoryRepository` | Files | `USER.md` / `AGENT.md` | under session memory root |
| Long-term memory | `Mem0LongTermMemoryRepository` | mem0 | vectors in OpenSearch (`mem0_memories`) + local SQLite **history log only** | `OPENSEARCH_MEM0_INDEX`, `LTM_USER_ID` |

Workers: `HistoryPersistWorker`, `CheckpointPersistWorker`, `LtmUpdateWorker` — started from `TurnService.ensure_ready()`.

## Turn history (OpenSearch)

After a turn, `TurnService` projects the ReAct trail into rows and enqueues them:

- `user` — current user text
- `assistant` — tool-call turns (with `tool_calls_json`) and the final reply
- `tool` — **full** tool bodies (`tool_name`, `tool_call_id`)

Docs are keyed by `turn_id` (UUID); `turn_index` is allocated contiguously per session. Replay into the LLM stubs prior tool bodies as `ref=<turn_id>`; `search_session` (or MCP) can fetch the full row by `ref=` / id.

## Checkpoints (OpenSearch)

Append-only session snapshots — one new document per successful turn (never overwrite). Used for durable floor state and future JIT / compression gating (`was_compressed`).

`ContextManager` / graph path can call `get_latest(session_id)`. Index fields include: `session_id`, `checkpoint_id`, `turn_index`, `updated_at`, `was_compressed`, floor dumps (`system`, `user_md`, `agent_md`, `ltm`, `start_turns`, `compressed`, `middle_turns`, `tail_turns`, `datetime_line`), plus `user_text` and `reply`.

See also the short note in [harness-graph.md](./harness-graph.md#checkpoints-opensearch).

## Session memory (OpenSearch append-only)

USER notes (`target=user`, keyed by `user_id`) and AGENT notes (`target=agent`, keyed by `session_id`) live in OpenSearch index `supersupport_session_memory` (`OPENSEARCH_MEMORY_INDEX`).

- **Write** (`memory_edit`): append a new document with `revision = latest+1` and the full markdown snapshot (never update-in-place).
- **Read** (F1 / tools): latest revision by partition key.
- No local `USER.md` / `AGENT.md` in the default path. Legacy `FileSessionMemoryRepository` remains for migration only.

Shown at **F1**. Empty slots are still rendered so the prefix shape stays stable. Nest passes `userId` into the harness so USER notes and LTM share the same identity.


## Long-term memory (mem0)

- **Write**: after each successful turn, `LtmUpdateWorker` calls mem0 `remember` with the turn messages, scoped to `user_id` (Nest `userId`, else `LTM_USER_ID`).
- **Read**: F6 pulls top memories for that `user_id` (session_id is metadata only; filter is by user).
- **Stores**: OpenSearch for vectors; mem0’s SQLite file is a **history log**, not the primary memory store.
- Agent does **not** edit LTM via tools — only automatic extraction. Session notes stay on `memory_edit` → files.

## Outbox order (post-turn)

```text
reply returned to caller
  → HistoryPersistWorker.enqueue(rows)
  → CheckpointPersistWorker.enqueue(snapshot)
  → LtmUpdateWorker.enqueue(messages, user_id)
```

Related: [context-floors.md](./context-floors.md) (what the LLM sees), [harness-class-diagram.md](./harness-class-diagram.md) (types + sequence).

## Session bootstrap (OpenSearch)

`POST /v1/sessions` persists `SessionConfig` (`system_prompt` + `mcp_servers` name→URL map) in OpenSearch index `supersupport_sessions` (`OPENSEARCH_SESSION_INDEX`), append-only. Credentials are never stored here. Local `config.json` is no longer used.

