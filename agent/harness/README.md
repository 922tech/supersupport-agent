## Session Context Structure

Session context is modular, ordered by immutability (stable → volatile).
It is modeled on LangGraph **`AgentState`** and managed by **`ContextManager`**.

```
System prompt                         # immutable  → state.system
Memory files (USER.md, AGENT.md)      # tool-mutable → state.user_md / state.agent_md
N starting turns                      # immutable  → state.start_turns
(Compressed context) + last N middle  # mutable    → state.compressed / state.middle_turns
last N turns                          # mutable    → state.tail_turns
datetime                              # turn-local → state.datetime_line
```

Honcho / fetched LTM: deferred (not on state yet).

### AgentState

Defined in [`state.py`](state.py):

| Field | Role |
|-------|------|
| `session_id`, `user_text`, `reply` | Turn I/O |
| `system`, `user_md`, `agent_md` | Stable / memory modules |
| `start_turns`, `compressed`, `middle_turns`, `tail_turns` | History windows |
| `datetime_line` | Turn clock |
| `messages` | Working LLM/tool-loop transcript (`add_messages`) |

### ContextManager

[`context.py`](context.py) — single class that:

1. **`build(session_id, user_text)`** — loads history + memory via repos, applies per-module + total budgets, returns a partial `AgentState` update (module fields).
2. **`to_llm_messages(state)`** — turns those modules + `user_text` into LangChain messages for the agent node.

Graph nodes do not assemble context ad hoc; they call `ContextManager`.

### Token budgets (v1)

| Module | Max tokens (approx) |
|--------|---------------------|
| System prompt | 800 |
| USER.md | 600 |
| AGENT.md | 600 |
| N starting turns | 1_200 |
| Compressed middle | 800 |
| Last N middle turns | 1_500 |
| Last N turns | 2_500 |
| Datetime | 40 |
| **Total** | **~8_500** |

Trim order when over total: middle → compressed → start (never system / memory / tail first).

N defaults: `start_n=2`, `middle_n=4`, `tail_n=6` (user+assistant pairs).

---

## Memory tools

All tools in [`tools.py`](tools.py): `memory_edit`, `memory_read`.

- `append` / `patch` on USER.md or AGENT.md
- Over budget → `MEMORY_TOO_LONG` (no silent truncate); model must patch a larger span

---

## Prompts

**All harness prompts:** [`prompts.py`](prompts.py) only.

## History (OpenSearch)

- Index `supersupport_history` **created by the app** on startup if missing.
- `content_embedding` mapped at **1536** dims; documents omit embeddings for now.
- Honcho LTM: deferred.
