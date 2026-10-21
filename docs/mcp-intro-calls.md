# Intro calls MCP

Booking / CRUD for intro–discovery calls. **Postgres** (`intro_calls`) is the source of truth; Nest exposes REST (UI) and MCP-over-HTTP (agent).

## Why meta-tools?

The agent does **not** bind every MCP tool into F2. That would churn the tool list and hurt prefix cache.

Instead:

1. **System prompt** names MCP servers only (e.g. `intro-calls`).
2. Core tools: `list_mcp_tools(server)`, `call_mcp_tool(server, tool_name, arguments_json)`.
3. Agent lists tools on demand, then calls them.

## MCP server

- Endpoint: `POST {NEST}/mcp/intro-calls`
- Auth: header `X-Harness-Key` = `HARNESS_API_KEY` (open if unset in dev)
- Methods: `initialize`, `tools/list`, `tools/call`

### Tools (discovered via `tools/list`)

| Tool | Purpose |
|------|---------|
| `create_intro_call` | email, availability, timezone, channel (+ optional notes) |
| `get_intro_call` | by id |
| `list_intro_calls` | optional `user_id`, `limit` |
| `update_intro_call` | partial update |
| `delete_intro_call` | by id |

Harness injects `session_id` / `user_id` from context vars when omitted.

## REST (panel)

| Method | Path | Auth |
|--------|------|------|
| `GET` | `/intro-calls` | JWT — list for user |
| `PATCH` / `PUT` | `/intro-calls/:id` | JWT |
| `DELETE` | `/intro-calls/:id` | JWT |
| `POST` | `/intro-calls` | harness key or JWT |

Sidebar **Intro calls** panel polls `GET /intro-calls`.

## Env

| Key | Where | Role |
|-----|--------|------|
| `HARNESS_API_KEY` | Nest + agent | MCP / harness write auth |
| `NEST_HTTP_URL` | agent | Default `http://127.0.0.1:3002` |
| `INTRO_CALLS_MCP_URL` | agent | Optional override of MCP URL |
| `MCP_SERVERS_JSON` | agent | Optional `{"name":"url",…}` registry |

## Code

- Nest: `app/api/src/intro-calls/`
- Harness client: `agent/harness/mcp_client.py`
- Meta-tools: `list_mcp_tools`, `call_mcp_tool` in `agent/harness/tools.py`
