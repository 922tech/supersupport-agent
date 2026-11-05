# Plan: Attachments + OpenSearch-only memory (no local durable data)

Status: proposed  
Depends on: existing `ref=` history stubs, append-only checkpoints, `SessionMemoryRepository` / `SessionConfig` file backends

## Goals

1. **Accept images (and later files)** on chat turns without putting binaries in history, checkpoints, or LTM.
2. **Move `USER.md` / `AGENT.md` into OpenSearch**, append-only (same multiversion pattern as checkpoints).
3. **No durable session data on local disk** — session bootstrap, memory, and asset blobs leave `SESSION_DATA_DIR`.

Non-goals (this plan): LiveKit image frames; OCR/caption pipelines; public CDN; changing Nest auth.

---

## Current state (baseline)

| Data | Today | Problem |
|------|--------|---------|
| Turn history | OpenSearch | OK — text only; tool bodies stubbed as `ref=` |
| Checkpoints | OpenSearch append-only | OK — must stay secret-free |
| `USER.md` / `AGENT.md` | Files under `SESSION_DATA_DIR` | Local durable state |
| `SessionConfig` (prompt + `mcp_servers`) | `sessions/{id}/config.json` | Local durable state |
| MCP keyring PEMs | `MCP_KEYS_DIR` | Stay as mounted secrets (not “session data”) |
| Client media | Unsupported | — |

---

## Part A — Attachments (images first)

### A1. Contract

**Upload (preferred)** — separate from the turn so binaries never ride the LLM path by accident:

```http
POST /v1/sessions/{session_id}/assets
Content-Type: multipart/form-data
# field: file (image/jpeg|png|webp|gif), max N MB

→ { "asset_id": "uuid", "mime": "image/jpeg", "bytes": 12345, "sha256": "…" }
```

**Turn** — reference only:

```json
{
  "text": "what is wrong with this screenshot?",
  "attachments": [
    { "asset_id": "uuid", "kind": "image" }
  ]
}
```

Rules:

- Reject unknown `asset_id`, wrong session, oversize, or disallowed MIME.
- Optional same-request upload later; v1 = upload-then-turn keeps the API simple.

### A2. Blob store (not OpenSearch, not history)

- New `AssetRepository`: `put(session_id, bytes, mime) → meta`, `get(session_id, asset_id) → bytes+meta`, `head(...)`.
- Backend: **S3/MinIO** (or any object store). OpenSearch is the wrong place for image bytes.
- Env: `ASSET_S3_ENDPOINT`, bucket, credentials; keys like `sessions/{session_id}/assets/{asset_id}`.
- TTL / GC: optional lifecycle rule; harness does not embed blobs in checkpoints.

### A3. History & context (no binaries)

**History user row** (OpenSearch) stores stub text only, e.g.:

```text
{user text}

image_ref=<asset_id> mime=image/jpeg sha256=…
```

Never base64/raw bytes in `HistoryMessage.content`, checkpoints, or `messages_json`.

**Current turn only (vision):**

- `ContextManager` / graph message build resolves `attachments` → multimodal image parts for **this** invoke.
- Prior turns in F5: show stub line only (same idea as tool `ref=`).
- Optional tool later: `get_attachment` / `search_session` with `image_ref=` if the model needs pixels again — still do not rewrite history with bytes.

### A4. API / types (harness)

- Pydantic: `AttachmentRef { asset_id, kind: Literal["image"] }` on `TurnRequest`.
- `TurnService.handle`: validate assets exist; pass resolved image parts into graph for this turn only; persist stub in history via existing outbox.
- Stream/resume: attachments only on the originating user turn (not on resume).
- LiveKit: out of scope for v1 (audio path); revisit as Realtime image input if needed.

### A5. Tests

- Unit: stub formatting; reject bad MIME/size; history doc has no binary.
- E2E: upload → turn with `asset_id` → history stub → checkpoint has no asset bytes; second turn context shows stub not image parts.

---

## Part B — Session memory → OpenSearch (append-only)

### B1. Model

Mirror checkpoints:

| Target | Partition key | Index (proposed) |
|--------|---------------|------------------|
| `user` | `user_id` | `supersupport_session_memory` |
| `agent` | `session_id` | same index, `target` field |

Document (each write = new doc, never update-in-place):

```json
{
  "memory_id": "uuid",
  "target": "user" | "agent",
  "user_id": "...",
  "session_id": "...",
  "revision": 3,
  "content": "# full markdown snapshot\n...",
  "updated_at": "ISO-8601"
}
```

- **`write`**: allocate `revision = latest+1`, **append** full snapshot (same semantics as today’s overwrite-file, but versioned).
- **`read`**: `get_latest(target, user_id|session_id)` sort `revision` / `updated_at` desc, `size: 1`.
- No local files; drop `FileSessionMemoryRepository` as default (keep interface).

### B2. Implementation sketch

- `OpenSearchSessionMemoryRepository(SessionMemoryRepository)` in `harness/repos/memory.py`.
- Wire via `clients.get_memory_repo()`; env `OPENSEARCH_MEMORY_INDEX`.
- `memory_edit` tool unchanged at the tool surface; repo backend swaps.
- Context F1 still reads “latest” markdown string — no floor shape change.
- Optional: one-shot migration script file → OS append for existing `SESSION_DATA_DIR` trees.

### B3. Tests

- Append two writes → `get_latest` is second; first revision still queryable.
- In-memory fake already used in unit/e2e; add OS integration test behind a flag or Testcontainers later.

---

## Part C — No local durable session data

Attachments + memory alone still leave **`SessionConfig` on disk**. Extend the same principle:

### C1. SessionConfig → OpenSearch

- Index `supersupport_sessions` (or fold into memory index with `target=session_config`).
- Fields: `session_id`, `system_prompt`, `mcp_servers`, `created_at`, **append-only revisions** if prompt/servers can change; else single-create + read.
- Replace `sessions/{id}/config.json` I/O in `HarnessSession.create_session` / `get_session_config`.
- API unchanged: `POST/GET /v1/sessions`.

### C2. What may remain local

| Path | Verdict |
|------|---------|
| `SESSION_DATA_DIR` session files | **Remove** as source of truth |
| Asset blobs on local disk | **No** — object store only |
| `MCP_KEYS_DIR` PEMs | **Keep** (secret mount / K8s secret) — not session content |
| mem0 SQLite history log | Separate follow-up; not part of USER/AGENT move |
| Temp decode buffers for vision | RAM only for the turn |

### C3. “No local data” acceptance criteria

- Fresh deploy with empty disk (except key mounts) can: create session, turn, memory_edit, upload image, restart process, resume session + memory + asset by id from OpenSearch/object store.
- Grep/CI check: harness write paths under `SESSION_DATA_DIR` gone or read-only migration.

---

## Suggested sequencing

```text
1. B — OpenSearchSessionMemoryRepository (USER/AGENT append-only)
2. C1 — SessionConfig in OpenSearch (delete config.json dependency)
3. A2+A3 — AssetRepository + history stubs + turn multimodal (current turn only)
4. A1 — POST /v1/sessions/{id}/assets + TurnRequest.attachments
5. Docs + OPENAPI regen + e2e branches (upload→turn→stub replay)
6. Optional: migrate script; GC/TTL for assets; get_attachment tool
```

Rationale: memory/session moves are pure backend swaps with existing APIs; attachments need store + API + context changes and benefit from sessions already living in OS.

---

## Docs / diagram updates (when implementing)

- `docs/history-and-memory.md` — memory index; asset stubs vs tool `ref=`
- `docs/harness-class-diagram.md` — `AssetRepository`, OS memory repo; drop file memory as default
- `docs/context-floors.md` — F1 still markdown; current-turn multimodal note
- `docs/OPENAPI.json` — assets endpoint + `attachments` on turn

---

## Open decisions (resolve at implement start)

1. **Object store product** — MinIO in-compose vs cloud S3 (API the same).
2. **Memory write semantics** — full snapshot per append (recommended) vs patch events.
3. **SessionConfig mutability** — create-once vs append revisions.
4. **Max image size / count per turn** — e.g. 4 MB × 3.
5. **Whether Nest proxies uploads** or clients hit harness assets URL directly (auth).
