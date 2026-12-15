# Harness as a Python package

Use `harness` in-process from another Python app. Auth, HTTP, and tenancy stay in the host; the harness owns sessions, turns, tools, history, and memory.

The FastAPI app under `api/` is an optional HTTP adapter around the same entry points. Nest (or any BFF) can keep calling HTTP; a Python host can import the package directly and skip that layer.

## Install

From the `agent/` directory (editable):

```bash
pip install -e .
# or with the HTTP server extras used by api/main.py:
pip install -e ".[dev]"
```

Package name: `supersupport-harness`. Import surface: `harness`.

Configure via env / `agent/.env` the same way the HTTP server does (`OPENROUTER_*`, OpenSearch, mem0, etc.). Call `TurnService.ensure_ready()` (or `get_turn_service().ensure_ready()`) once at process start so workers and indexes warm up.

## Mental model

```text
host app
  └─ TurnService / HarnessSession     # public Python API
        ├─ SupportAgentGraph          # ReAct + tools
        ├─ history / checkpoint / LTM workers
        └─ session config (F0 prompt, MCP map, flags)
```

Host responsibilities:

- Authenticate the end user
- Decide `session_id` / `user_id`
- Pass plaintext MCP headers (or decrypt sealed creds yourself)
- Map stream callbacks to your transport (WS, SSE, in-process queues)

Harness responsibilities:

- Session bootstrap and config
- Running a turn / HITL resume
- Tool catalog, MCP allowlist, approval mode
- Persisting history, checkpoints, optional LTM

## Bootstrap a session

```python
from harness import get_turn_service

svc = get_turn_service()
svc.ensure_ready()

cfg = svc.session.create_session(
    session_id="sess_123",          # or omit and generate upstream
    system_prompt="You are SuperSupport for Acme.",
    mcp_servers={"intro-calls": "https://mcp.example/intro/mcp"},
    max_messages=100,
    memory_enabled=True,   # USER.md / AGENT.md + memory_edit / memory_read
    ltm_enabled=False,     # no LTM fetch or post-turn enqueue
)
```

### Session flags

| Flag | Default | When false |
|------|---------|------------|
| `memory_enabled` | `true` | No `USER.md` / `AGENT.md` in context; omit `memory_edit` / `memory_read` |
| `ltm_enabled` | `true` | No LTM snippets in context; no post-turn LTM enqueue |

The flags are independent. Example: keep markdown memory, skip LTM:

```python
svc.session.create_session(
    session_id="sess_no_ltm",
    system_prompt="...",
    memory_enabled=True,
    ltm_enabled=False,
)
```

## Run a turn (blocking)

```python
from harness import handle_turn, ApprovalMode

result = handle_turn(
    "What's on my ticket?",
    session_id="sess_123",
    user_id="user_42",
    approval_mode=ApprovalMode.CONFIRM,  # or "auto" / "confirm"
    mcp_tools="all",                     # or {"intro-calls": ["book_slot"]}
    mcp_headers={"Authorization": "Bearer ..."},  # host-supplied, never stored
    speak=False,
)

print(result.reply, result.status, result.confirmation_id)
# result.pending holds the HITL payload when status is awaiting_confirmation
```

Prefer `TurnService` when you already hold a service instance:

```python
result = svc.handle(
    "Save a note via write_record",
    session_id="sess_123",
    user_id="user_42",
    mcp_tools={"qa-mcp": ["write_record"]},
    mcp_headers=headers,
)
```

## Streaming without FastAPI

Wire callbacks; the harness pushes status/token/audio/confirmation events. You own the wire format.

```python
chunks: list[str] = []

result = svc.handle(
    "Explain the last change",
    session_id="sess_123",
    user_id="user_42",
    speak=False,
    on_status=lambda text: print("status:", text),
    on_token=lambda text: chunks.append(text),
    on_token_clear=lambda: chunks.clear(),
    on_checkpoint=lambda c: print("checkpoint", c),
    on_usage=lambda u: print(
        f"tokens in={u['input_tokens']} out={u['output_tokens']} "
        f"fill={u['fill']:.0%}"
    ),
    on_confirmation=lambda pending: print("need confirm:", pending),
)
```

### Live usage events

With `stream_usage` enabled on the OpenRouter client, each LLM round emits
`usage` (NDJSON `type=usage` / `on_usage`) carrying cumulative
`input_tokens` + `output_tokens` from the API, plus `context_used` /
`context_budget` / `fill` (tiktoken vs `budget_total`). The same fields
are copied onto `TurnResult` and the stream `final` event.

Mid-turn durability: every 3 successful tool rounds (or ≥60s since last mid-turn snapshot), the harness appends a `running` checkpoint and emits NDJSON `type=checkpoint` / `on_checkpoint` with `checkpoint_id`, `session_id`, `status`, and `tool_rounds`. Configured per session via `mid_turn_checkpoint_every_n` / `mid_turn_checkpoint_min_interval_s` on create-session (defaults 3 and 60).

Audio (when `speak=True`): `on_audio_start`, `on_audio_chunk`, `on_audio_end`, `on_audio_abort`.

The NDJSON shapes used by `POST /v1/turn/stream` live in `api/main.py` as an HTTP mapping of these same callbacks — copy that pattern only if you want identical event JSON.

## HITL resume

```python
from harness import CheckpointStatus

if result.status == CheckpointStatus.AWAITING_CONFIRMATION:
    resumed = svc.resume(
        result.session_id,
        result.confirmation_id,
        decision="approve",          # or "reject"
        # arguments={...},           # optional arg override on approve
        mcp_headers=headers,         # re-send; never stored on pause
        speak=False,
        on_token=lambda t: print(t, end=""),
    )
```

Validate overrides before resume if the host accepts edited args:

```python
svc.validate_resume_arguments(session_id, confirmation_id, arguments)
```

## Session state, history, memory helpers

```python
hs = svc.session

state = hs.get_session_state("sess_123")
history = hs.list_history("sess_123", limit=50, offset=0)
hits = hs.search_history("sess_123", q="refund", top_k=5)

# Direct markdown memory (honors your product auth — harness does not)
text = hs.get_memory("user", user_id="user_42")

# Purge session-scoped OpenSearch data (history + config + checkpoints).
# Does not delete USER.md / AGENT.md or mem0 LTM.
counts = hs.delete_session("sess_123")
# -> {"history": N, "config": N, "checkpoints": N}
```

HTTP: `DELETE /v1/sessions/{session_id}` returns the same counts.

## Tools for custom voice / realtime loops

When the host drives the LLM (e.g. LiveKit), list and invoke harness tools without a full text turn:

```python
from harness.tools import list_openai_tools, invoke_tool

tools = list_openai_tools()  # respects bound TurnScope.memory_enabled
out = invoke_tool(
    "ledger_get",
    {"key": "ticket"},
    session_id="sess_123",
    user_id="user_42",
)
```

## MCP credentials

- **In-process:** pass decrypted `mcp_headers: dict[str, str]` into `handle` / `resume`.
- **HTTP adapter:** clients send sealed `mcp_credentials` + `mcp_key_alias`; `api/main.py` unseals via `harness.cipher.mcp_headers_from_sealed` then calls the same service methods.

Do not persist MCP secrets on the session config — only the server URL map belongs in `create_session(mcp_servers=...)`.

## Public exports

```python
from harness import (
    ApprovalMode,
    CheckpointStatus,
    StreamEventType,
    ConfirmationRequired,
    PendingConfirmation,
    HarnessSession,
    get_harness_session,
    TurnResult,
    TurnService,
    get_turn_service,
    handle_turn,
    TurnScope,
    bind_turn_scope,
    make_turn_scope,
)
```

## HTTP adapter (optional)

```bash
# from agent/
./api/run.sh   # or: uvicorn api.main:app --host 0.0.0.0 --port 8001
```

Routes (`/v1/sessions`, `/v1/turn`, `/v1/turn/stream`, `/v1/turn/resume`, …) are thin wrappers: validate HTTP bodies, unseal MCP creds, call `TurnService`, map exceptions to status codes. Product auth belongs in the host BFF (e.g. Nest), not in the harness core.
