# Context floors (prefix-cache friendly)

`ContextManager.to_llm_messages` builds the chat prompt in **stable → volatile** order so providers can reuse the longest matching prefix.

## Floor order (first → last)

| Floor | Content | Notes |
|-------|---------|--------|
| **F0** | System prompt | Own `SystemMessage` |
| **F1** | `USER.md` + `AGENT.md` | Session memory only (empty slots still shown) |
| **F2** | Tool schemas | API `tools=` channel — **not** in the message list |
| **F3** | Start turns | Real `HumanMessage` / `AIMessage` / stubbed `ToolMessage` |
| **F4** | Compressed middle | One `SystemMessage` note when the middle window overflows |
| **F5** | Middle + tail turns | Real messages; **prior tool bodies → short `ref=` stubs** |
| **F6** | LTM + datetime | Volatile; **after** history so they do not break the prefix early |
| **Roof** | Current `user_text` | Final `HumanMessage` |

Within a single ReAct turn, F0–F6 are built **once**; later agent steps only append the in-turn tool trail (full live tool outputs).

## Tool outputs

| When | What the model sees |
|------|---------------------|
| Same turn (ToolNode) | Full tool JSON |
| Later turns (history replay) | Stub: `ref=<turn_id> name=…` — fetch via `search_session` with `ref=` or MCP |

Langfuse `start_turns` / `middle_turns` / `tail_turns` strings are **budget + debug dumps** (may include full tool text). They are **not** what is sent as chat messages.

## Durable signals

- `was_compressed` on `AgentState` and append-only OpenSearch checkpoints (for future JIT gating).
- History / checkpoint / LTM writes are **outboxed** after a successful turn (non-blocking).

## Voice / LiveKit

Live voice uses the **same** floor list: `ContextManager.to_voice_instructions` calls `build` → `to_llm_messages`, then flattens `BaseMessage`s to a string for Realtime `instructions`. The current user utterance stays in LiveKit chat context (roof omitted by default).

## AgentState (single schema)

Floors are **`ContextFloors`**; graph state is **`AgentState(ContextFloors)`**. OpenSearch docs are `checkpoint_doc(AgentState)`. `CONTEXT_FLOOR_KEYS` is derived from `ContextFloors` annotations.

- Floors F0–F6 are fields on that type (`CONTEXT_FLOOR_KEYS` / `floors_of`).
- Durable docs are built only via `checkpoint_doc` (not a parallel key list).
- Runtime-only: `messages`, `paused`. Durable resume trail: `messages_json`.
- Ephemeral agent **scratchpad** (todos/plans cleared each turn) is **deferred** — not `AGENT.md`, not `AgentState` rename.
