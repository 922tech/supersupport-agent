# Bridge hooks ↔ AZM / RAGFlow SDK contract

External **bridges** (agent hooks) let a canvas agent on AZM gate or prep a harness turn without becoming the main chat brain. The harness owns ReAct (`agent` ↔ `tools`); the canvas is a child call via `ragflow_sdk.AzmAgentClient` (also used as the AZM agent SDK).

Code: `agent/harness/bridge.py` (`BridgeInput` / `BridgeOutput` / `AzmAgentBridgeClient`).  
Graph wiring: [harness-graph.md](./harness-graph.md). Design notes: [plans/harness-bridge-pre-post-turn.md](./plans/harness-bridge-pre-post-turn.md).

## When each hook runs

| Phase | Where | Loop? |
|-------|--------|--------|
| `pre_turn` | Before the graph runs (`TurnService`, gated by `hooks_enabled`) | No — one call; reject only patches context or aborts |
| `post_draft` | After a non-tool assistant draft (`bridge` graph node) | Yes — reject → System feedback → agent again until approve / `max_feedback_calls` / error |

Inactive or missing bridge config → behavior unchanged (no canvas call).

## Env / DI

| Setting | Env | Role |
|---------|-----|------|
| `azm_agent_base_url` | `AZM_AGENT_BASE_URL` | `{base}/api/{version}` |
| `azm_agent_api_key` | `AZM_AGENT_API_KEY` | Bearer auth |
| `azm_agent_api_version` | `AZM_AGENT_API_VERSION` | default `v1` |

If URL/key are unset, harness uses `StubAgentBridgeClient` (always `approved: true`). Live path: `get_agent_bridge()` → `AzmAgentBridgeClient(AzmAgentClient(...))`.

## Binding config (session / turn)

```yaml
bridges:
  pre_turn:
    enabled: true
    canvas_id: "prep-context"   # AZM agent / workflow id
    execution: jit              # jit | workflow_run
    on_reject: continue         # continue | abort_turn
    context:
      n_last_turns: 8
      include: [user, assistant, tool]
  post_draft:
    enabled: true
    canvas_id: "rubric-gate"
    execution: jit
    max_feedback_calls: 3
    context:
      n_last_turns: 6
      include: [user, assistant, tool]
```

Resolution: profile → session → turn (field replace; turn may be sparse). Clamps: `n_last_turns` ≤ 32, `max_feedback_calls` ≤ 16. Active only when `enabled` and non-empty `canvas_id`.

`hooks_enabled` (session/turn) gates before/after soft hooks **and** the pre-turn bridge. Post-draft still follows `bridges.post_draft.is_active()`.

## Execution modes (SDK)

Same I/O contract either way. Harness always waits for a **final** to drive approve/reject / pre-turn patch.

| `execution` | SDK | HTTP | Streaming |
|-------------|-----|------|-----------|
| `jit` (default) | `AzmAgentClient.jit_run(...)` | `POST /agents/chat/completions` | SSE → `on_event` (UI status only); final from last `structured` / `content` |
| `workflow_run` | `run_workflow` then `wait_run` | `POST /agents/{id}/workflow-runs` + poll | Sparse status; final from run `structured` / `output` / `data` / `content` |

Call shape (jit):

```python
client.jit_run(
    canvas_id,
    query=user_text or draft or None,
    inputs=bridge_input.to_inputs(),  # exact contract below — no free-form extras
    session_id=session_id or None,
    stream=True,                      # harness default for jit
    user_id=user_id,
)
```

`workflow_run` path keeps `workflow_run_id` on `BridgeOutput` / turn state. `stop()` is local abort only until the agent API exposes cancel.

## Input contract (harness → canvas)

Sent only as `inputs` on the AZM call (`BridgeInput.to_inputs()`). No `kwargs` / side channel.

```json
{
  "round": 1,
  "max_feedback_calls": 3,
  "phase": "pre_turn",
  "session_id": "...",
  "user_text": "...",
  "draft": "",
  "context": {
    "n_last_turns": 6,
    "include": ["user", "assistant", "tool"],
    "messages": [
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ]
  }
}
```

| Field | Meaning |
|-------|---------|
| `phase` | `pre_turn` \| `post_draft` — branch inside one canvas if reused |
| `round` / `max_feedback_calls` | Pre-turn fixed `1`/`1`. Post-draft: harness revise counter |
| `user_text` | Current user utterance |
| `draft` | Empty on pre-turn; current assistant candidate on post-draft |
| `context.messages` | Packed recent turns (+ in-turn trail on post-draft), roles filtered by `include` |

## Output contract (canvas → harness)

**Final** structured payload only (not reasoning SSE). Nested under `structured` / `bridge` / `data` / `output` is accepted if it carries the fields.

```json
{
  "approved": true,
  "feedback": null,
  "persist_history": false,
  "history_content": null
}
```

| Field | Pre-turn | Post-draft |
|-------|----------|------------|
| `approved` | `false` + `on_reject: abort_turn` → skip graph; else continue with feedback as System patch | `true` → END; `false` → inject feedback, loop |
| `feedback` | string or JSON; agent-facing inject is **System**, no “judge” jargon | same |
| `persist_history` | if true, queue a system/`bridge` history row at `commit_turn` only | same |
| `history_content` | optional body when persisting (else serialized `feedback`) | same |

Invalid / missing / non-bool `approved`, transport errors, empty stream → treat as **`approved: true`** (accept draft / continue). Log on traces; do not enter reject loop.

Reasoning / SSE events → UI emitters only. Never history, never LTM. LTM stays harness-owned and ignores `persist_history`.

## Canvas author checklist

1. Read `inputs.phase`, `round`, `max_feedback_calls`, `user_text`, `draft`, `context.messages`.
2. Emit reasoning as stream events if useful for the UI.
3. End with a JSON final that includes boolean `approved` (and optional `feedback` / `persist_history`).
4. On reject, put actionable revision notes in `feedback` — plain language, no harness/judge labels.
5. Do not rely on resumable child runs; cancel/crash does not reattach.

## Soft hooks vs bridges

`TurnHooks` (`before_turn` / `after_turn` in `hooks.py`) are in-process Python callbacks. Bridges are the **external** canvas path above. Both honor `hooks_enabled` for the pre-turn side; only bridges use this AZM I/O contract.
