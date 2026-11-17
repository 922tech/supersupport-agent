# E2E soak plan (runtime gate → real LLM)

Automate. Do not drive compression by hand. Two phases:

1. **Runtime soak with a mock OpenAI-compatible server** — prove the harness does not crash; workers / OpenSearch / HITL / compress / ledger / memory wiring hold. Deterministic tool and compress replies.
2. **Real LLM soak** — only after phase 1 is green. Same scripts with a live model. Soften byte-exact F4 asserts; still hard-fail on wiring bugs.

Phase 1 is the production wiring gate. Phase 2 is the model-quality gate. Skip voice/TTS.

Unit tests already cover pure fold/carry-forward/single-shot/HITL edges with fakes. E2E only covers bugs that need a real API process, OpenSearch refresh, workers, HTTP stream, or mock-controlled summarizer/MCP.

---

## What changed vs the old draft

| Old assumption | Current truth |
|---|---|
| `middle_n: 1` for a fast soak | Too early / unrealistic. Use **`middle_n: 4`** (production `Settings` default) or `0` (= server default). |
| Incremental watermark; 2nd compress merges prior F4 | **Single-shot**: each overflow summarizes the full dropped middle with **empty prior**. |
| Quiet turns after compress keep identical F4 bytes | After first overflow, each new turn grows the middle and **re-summarizes**. Byte-stable carry-forward applies when middle **fits** (`len(middle) <= middle_n`) or when summarizer **fails** (timeout/reject → prior kept). |
| Precision survives inside F4 across overflows | **Ledger** holds amounts/limits/names/rules per session; F4 is a disposable catalog. |
| Default / empty user for memory | **No default user.** USER.md / AGENT.md require explicit `user_id`. |

---

## Phase 1 — mock OpenAI runtime

### Stack

1. Real OpenSearch (compose), indexes `*_qa_$RUN_ID`.
2. Harness API process (not TestClient-only) so checkpoint/history workers + refresh are real.
3. Mock OpenAI server (`OPENROUTER_BASE_URL`).
4. Stub MCP for HITL (write / hang / error). Prefer stub over real intro-calls.
5. X25519 key under `MCP_KEYS_DIR` for sealed creds.
6. Empty `SESSION_DATA_DIR` tmpdir; file-watch for regressions.

### Session create knobs

```json
{
  "system_prompt": "...",
  "middle_n": 4,
  "max_messages": 200,
  "memory_enabled": true,
  "compress_prompt": "",
  "compress": {},
  "mcp_servers": {"qa-mcp": "http://127.0.0.1:.../mcp"}
}
```

Turns and memory calls always pass an explicit `user_id`.

Window math (defaults `start_n=2`, `middle_n=4`, `tail_n=6`): middle only exists once total turn-groups exceed `start_n + tail_n`; first overflow needs **more than** `start_n + middle_n + tail_n` groups (typically ≥13 turns). Drive short mock replies — do not lower `middle_n` to 1 just to finish faster.

### Observable proof

`/state` does not expose F4. Read latest checkpoint from OpenSearch (or a QA-only debug field).

Mock OpenAI must expose the last summarizer request body so e2e can assert **prior F4 was not merged** (`prior_compressed` empty / no previous summary block).

Ledger/memory: use `POST /v1/tools/call` (`ledger_*`) and `/v1/memory` so precision and cross-session checks are not LLM-flaky.

### Scenario groups (Behave)

| Folder | Realistic bugs under test |
|---|---|
| `bootstrap/` | Create/get with `middle_n` 4 and `0`; no local files |
| `compression/` | First overflow → F4; later overflow single-shot (no prior merge); ledger survives re-summarize; summarizer timeout/reject keeps prior; budget shed keeps F4 |
| `ledger/` | set/get/unset; session isolation; survives compress |
| `memory/` | AGENT.md follows `user_id` across sessions; no cross-user bleed; missing `user_id` rejected |
| `hitl/` | Refresh race; chained pause; supersede; TTL; double-resume; reject; empty/override args; MCP fail-after-claim; auth required on resume |
| `housekeeping/` | Continuous file-watch on `SESSION_DATA_DIR` |

### Compression asserts (phase 1)

1. Overflow #1: `was_compressed=true`, `compressed` non-empty.
2. Overflow #2: summarizer request has **no prior note body**; F4 still non-empty (text may change).
3. Summarizer timeout / rejected body: F4 **unchanged**, turn still completes.
4. Ledger key set before/after overflow still readable via `ledger_get`.
5. No unexpected files under `SESSION_DATA_DIR`.

Do **not** assert “quiet turns keep the same compressed bytes while history keeps growing” — that encoded the old incremental watermark.

### HITL asserts (unchanged intent)

Immediate GET state after stream pause sees same `confirmation_id`; resume without creds fails when auth required; empty args preserve pending; override reaches MCP; reject → `USER_REJECTED`; chained write completes cid1 before awaiting cid2; supersede; double resume replay-safe; TTL → `tool_timed_out`; MCP exception after claim still completes.

### Housekeeping

- Checkpoint never stores MCP headers/creds
- `memory_enabled=false` spot check (optional)
- History near `max_messages` → 400
- History visible within N seconds after complete (worker lag)

Pass phase 1 only if every hard assert passes. Dump last NDJSON + latest checkpoint on failure.

---

## Phase 2 — real LLM

Same runner, live `OPENROUTER_*`. Keep `middle_n: 4`. Soften F4 text asserts; still require non-empty after overflow, ledger roundtrip, no local files, HITL wiring. Tag failures `wiring` vs `model`.

---

## Behave layout

```text
agent/tests/e2e/
  behave.ini
  features/
    environment.py
    steps/
    bootstrap/*.feature
    compression/*.feature
    ledger/*.feature
    memory/*.feature
    hitl/*.feature
    housekeeping/*.feature
  support/
```

```bash
cd agent/tests/e2e
behave -D llm=mock -D base_url=http://127.0.0.1:8080 -D middle_n=4
behave --tags=@mock
behave --dry-run
```

---

## Order of work

1. Mock OpenAI (chat + stream + summarizer sniff + timeout/reject switches).
2. Checkpoint helper (OpenSearch get_latest).
3. Wire Behave steps for bootstrap → compression → ledger → memory.
4. Stub MCP + HITL steps.
5. Green `@mock`; then `@real`.
