# Agent harness graph

Simple view of `SupportAgentGraph` (`agent/harness/graph.py`).

```mermaid
flowchart TD
    START([START]) --> agent

    agent[agent<br/>LLM + context]

    agent -->|has tool_calls| tools[tools]
    agent -->|final answer| END([END])

    tools --> agent

    tools --- retrieve_kb
    tools --- list_pages
    tools --- search_session
    tools --- memory_read
    tools --- memory_edit

    retrieve_kb[retrieve_kb]
    list_pages[list_pages]
    search_session[search_session]
    memory_read[memory_read]
    memory_edit[memory_edit]
```

## Tools

| Tool | What it does |
|------|----------------|
| `retrieve_kb` | Search product KB (vector / text / page filter) |
| `list_pages` | List KB page names + descriptions |
| `search_session` | Full-text search earlier turns in this session |
| `memory_read` | Read `USER.md` or `AGENT.md` |
| `memory_edit` | Append/patch `USER.md` or `AGENT.md` |

## Flow

1. `START` → `agent` (build context, call LLM with tools bound)
2. If the model emits **tool_calls** → `tools` → back to `agent`
3. If the model returns a normal reply → `END`
