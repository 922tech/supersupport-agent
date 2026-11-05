# HITL MCP confirmations (phases)

## Scope

- Gate **non-read** MCP calls (`call_mcp_tool`) before `tools/call`.
- Category comes from MCP `tools/list` metadata (already assumed); harness only classifies and pauses.
- Reuse append-only OpenSearch checkpoints (schema may change freely).
- **Supersede:** any new user turn while paused auto-rejects pending and runs the new turn.
- **Channels:** Copilot UI = modal + resume API; live/phone = spoken confirm + next-utterance yes/no/other.
- **Auto-approve:** session/request `approval_mode` like Cursor CLI allow-all — skip harness HITL for mutating tools; DentalPin remains the hard security boundary.
- Out of scope here: F0/prompt injection, memory redesign, binding ERP tools into F2, DentalPin MCP server itself.

## Architecture

```mermaid
sequenceDiagram
  participant UI as Client_UI_or_Voice
  participant H as Harness
  participant CP as Checkpoint_OS
  participant MCP as DentalPin_MCP

  UI->>H: turn_stream text
  H->>H: LLM emits call_mcp_tool
  alt read OR approval_mode auto
    H->>MCP: tools_call now
    H->>UI: tokens final
  else write_or_destructive confirm mode
    H->>CP: append awaiting_confirmation
    H->>UI: confirmation_required paused
    alt UI_or_voice approve
      UI->>H: turn_resume approve
      H->>MCP: tools_call
      H->>UI: tokens final
    else UI reject OR voice deny
      UI->>H: turn_resume reject
      H->>H: synthetic USER_REJECTED ToolMessage
      H->>UI: tokens final
    else new user message
      UI->>H: turn_stream new_text
      H->>CP: append superseded
      H->>H: cancel pending then new turn
    end
  end
```

## Approval mode (Cursor-style)

- Request field (and session default): `approval_mode`:
  - `confirm` (default) — pause on non-read MCP tools
  - `auto` — never pause; call MCP immediately (reads and writes)
- Propagate via ContextVar (same pattern as `tts_enabled` in `agent/harness/runtime.py`).
- Optional env default: `HARNESS_APPROVAL_MODE=confirm`.
- Live agent: same ContextVar from room/session userdata / Nest token mint path later; for phase 1 wire text API first, then livekit userdata.
- UI can expose a toggle (“allow agent to run tools without asking”); each turn sends the current mode. Changing to `auto` while paused supersedes/cancels pending then continues under auto.

Destructive vs write: under `auto`, **both** skip harness confirm (true allow-all). RBAC / confirm-proof on DentalPin still apply.

---

## Phase 1 — Core HITL (text `/v1/turn*`)

**Checkpoint schema** (`agent/harness/repos/checkpoint.py`): extend mapping for pause/resume fields (no multiversion migration needed):

- `status`: `complete` | `awaiting_confirmation` | `superseded` | …
- `confirmation_id`, `approval_mode`
- `pending`: `{ call_id, server, tool_name, arguments, category, tool_call_id }`
- `mcp_tools`: allowlist from the paused turn (restored on resume)
- `mcp_auth`: `true` if the turn had decrypted MCP headers — resume must **re-send** sealed `mcp_credentials` (never stored)
- `messages_json`: serialized working ReAct trail for this turn (enough to resume ToolMessage + agent)

Write pause snapshots **synchronously** (or flush worker) before returning `paused` so resume never races the outbox. Final/complete snapshots can stay on the existing background worker.

**Classifier** (small helper next to `agent/harness/mcp_client.py`):

- Prefer `_meta.dentalpin.category` / annotations from list payload.
- Cache `tools/list` per `(server, auth_fingerprint)` for the turn.
- Unknown → treat as non-read (fail closed when `approval_mode=confirm`).

**Gate** in `agent/harness/tools.py` `call_mcp_tool` (or thin wrapper used by a custom tools node in `agent/harness/graph.py`):

- If read or `approval_mode=auto` → existing `call_tool`.
- Else → raise/control `ConfirmationRequired` with pending payload; graph/turn catches, appends pause checkpoint, does **not** history-outbox a finished turn.

**Graph/turn control flow** (`graph.py`, `turn.py`):

- Replace blind `ToolNode` path for this case with a tools step that can abort the invoke as paused.
- `handle()` / stream worker: on pause, emit events and end without `final` reply success path.

**Stream protocol** (`agent/api/main.py`):

- `confirmation_required` — id, server, tool, args, category, call_id
- `paused` — session_id, confirmation_id
- Keep existing token/status/audio/final/error

**Resume API:** `POST /v1/turn/resume`

```json
{ "session_id", "confirmation_id", "decision": "approve"|"reject", "reject_reason?" }
```

NDJSON same as stream. Approve → MCP call → continue graph from checkpoint messages → history+checkpoint complete. Reject → synthetic tool result → continue.

**Supersede** in `TurnService.handle` start:

- If `get_latest(session).status == awaiting_confirmation` → append superseded + synthetic cancel for pending → then run new user text as a normal turn.

**MCP list payload:** extend `list_mcp_tools` to forward annotations/`_meta` (needed for classify only).

---

## Phase 2 — Session auth plumbing for DentalPin MCP (minimal for HITL)

Only what HITL needs to call MCP under the right user:

- Richer server config / per-turn Bearer ContextVar on `mcp_client.mcp_request` (e.g. `Authorization` from turn request `mcp_bearer` or session store).
- No god key on the hot path.

(DentalPin MCP implementation stays on their side.)

---

## Phase 3 — Live voice / telephone

In `agent/livekit_agent/agent.py` tool path (same gate):

- On non-read + `confirm`: do not MCP; stash pending on session userdata + checkpoint; **speak** confirm question; set `awaiting_voice_confirmation`.
- Next user utterance:
  - affirm → approve resume (MCP then continue)
  - deny → reject resume
  - other → **supersede** and treat text as new user turn
- Timeout / disconnect → auto-reject pending.
- `approval_mode=auto` on live session userdata → no spoken admit, MCP immediately.

No dependency on DentalPin web modal for PSTN.

---

## Phase 4 — Client knobs + Nest passthrough

- Nest voice/Copilot proxy: forward `approval_mode` on turn/resume; optional session default.
- Document stream events + resume for DentalPin Nuxt (they own modal UX).
- Panel (if used): simple toggle “Auto-run tools” → sends `approval_mode=auto|confirm`.

---

## Files to change (primary)

| Area | Files |
|------|--------|
| Runtime flag | `agent/harness/runtime.py` |
| MCP + classify | `agent/harness/mcp_client.py`, `agent/harness/tools.py` |
| Pause/resume loop | `agent/harness/graph.py`, `agent/harness/turn.py` |
| Checkpoint | `agent/harness/repos/checkpoint.py`, `agent/harness/checkpoint_worker.py` |
| HTTP | `agent/api/main.py` |
| Live | `agent/livekit_agent/agent.py` |
| Nest (phase 4) | turn proxy / live room metadata as needed |

## Success criteria

1. Read MCP tools never pause.
2. Write/destructive + `confirm` → `confirmation_required` / `paused`; no MCP until approve.
3. Approve → mutation via MCP → model continues → history written once.
4. Reject → no mutation → model continues with cancel result.
5. New user message while paused → supersede → new turn.
6. `approval_mode=auto` → mutating tools run without harness confirm.
7. Live/phone: spoken yes/no/other with same pending+supersede semantics.
8. DentalPin can still refuse unauthorized calls.

## Default decisions locked in

- Supersede on any new user turn while paused.
- `approval_mode=auto` skips HITL for **all** non-read tools.
- Default mode `confirm`.
- Checkpoint schema extended in place (no dual-read multiversion).
- Phase 1 text stream first; voice admit in phase 3.

## Implementation todos

1. Phase 1: extend checkpoint schema; gate `call_mcp_tool`; pause/resume/supersede; stream events + `/v1/turn/resume`
2. Phase 2: per-turn DentalPin Bearer/header wiring on `mcp_client`
3. Phase 3: LiveKit spoken confirm + affirm/deny/supersede; respect `approval_mode`
4. Phase 4: Nest passthrough + `approval_mode` toggle docs/UI wiring
