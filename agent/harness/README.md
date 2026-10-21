## Session context

Prefix-cache-friendly floors (F0–F6): see [`docs/context-floors.md`](../../docs/context-floors.md).

`ContextManager.build` / `to_llm_messages` own assembly. History windows are real chat messages; prior tool outputs replay as `ref=` stubs. LTM + datetime sit at **F6** (after history).

### AgentState (high level)

| Field | Role |
|-------|------|
| `session_id`, `user_text`, `reply` | Turn I/O |
| `system`, `user_md`, `agent_md` | F0 / F1 |
| `start_turns`, `compressed`, `middle_turns`, `tail_turns` | Budget modules (+ structured groups cached on ContextManager) |
| `ltm`, `datetime_line` | F6 |
| `was_compressed` | Durable compression signal |
| `messages` | In-turn ReAct transcript |

### Token budgets (v1)

Same module caps as before (~8500 total). Trim order when over: middle → compressed → start.

### Tools

Core tools in [`tools.py`](tools.py). MCP actions via `list_mcp_tools` / `call_mcp_tool` — [`docs/mcp-intro-calls.md`](../../docs/mcp-intro-calls.md).

### Prompts

**All harness prompts:** [`prompts.py`](prompts.py) only.

### Persistence

- History: OpenSearch (outboxed; tool rows + refs)
- Checkpoints: append-only OpenSearch
- LTM: mem0 scoped by Nest `user_id`
- Diagrams / voice: [`docs/`](../../docs/)
