# Harness E2E — mock → real model → production

Plan for how we soak-test the support-agent harness from local wiring gates
through live-model tool use and into production confidence.

Sibling runtime notes (scenario inventory, window math, HITL edges) live in
[`agent/tests/e2e/e2e_test_scenario.md`](../../../agent/tests/e2e/e2e_test_scenario.md).
This document is the **approach and promotion ladder**, not a duplicate feature list.

---

## Goal

Prove, in order:

1. The **process** is correct (API + workers + OpenSearch + HITL + compress + ledger/memory).
2. A **real model** will call the right tools against that process (hard trajectory).
3. Tool choice / args / answers are **good enough** under graded evaluators (AgentEvals / OpenEvals / DeepEval).
4. The same suite can run as a **release gate** before promoting a harness build.

Voice/TTS stays out of scope until text+tool gates are green.

---

## Non-negotiables (learned the hard way)

| Rule | Why |
|---|---|
| `-D llm=real` only **unskips** `@real` Behave tags | It does **not** retarget the harness LLM. |
| Real runs require harness `OPENROUTER_BASE_URL` → live OpenRouter (not mock `:18080`) | Mock replies `ok turn N` with **empty tool_calls** — soft asserts can pass while zero tools fire. |
| Declared model lives in case YAML `run.model` (override `-D model=` / `E2E_MODEL`) | Must match harness `OPENROUTER_MODEL`. |
| Mock HITL / compress stays under `features/hitl`, `features/compression`, etc. | Do **not** rewrite those under `features/scenarios/` — different job. |
| Soft text asserts on `@real`; hard asserts on **wiring + tool trajectory** | Model prose flakes; missing `ledger_get` / wrong MCP path is a fail. |
| Setup/seed is ours (`World`), not DeepEval/AgentEvals | Those score trajectories; they do not own session/OpenSearch/MCP lifecycle. |

**Fingerprints that the run was still on mock:** assistant text like `ok turn 11`, Langfuse generation with `tool_calls: []` on a prompt that demanded tools, sub-100ms “LLM” latency.

---

## Architecture of the suite

```text
Gherkin Feature  ──tags──►  @mock | @real | @gate1 | @gate2 | @risk-* | @hitl
        │
        ▼
 ScenarioCase (YAML or table Given)     meta / setup / script / expect / run
        │
        ▼
 World.apply                            reset stub MCP → create session → seed
        │                                 ledger | memory | history | checkpoint
        ▼
 Script steps                           turn / fill / resume  (+ ScenarioTrace)
        │
        ▼
 Expect                                 state (hard) + trajectory (hard on real)
                                        + optional rubric ids (Gate 2 scoring later)
```

| Piece | Owns |
|---|---|
| `support/scenario.py` | `ScenarioCase`, `World`, `ScenarioTrace`, YAML load (PyYAML) |
| `features/scenarios/` | Controlled declarative cases (setup → script → expect) |
| `features/{bootstrap,compression,ledger,memory,hitl,housekeeping}/` | Domain wiring soaks (mostly `@mock`) |
| `support/mock_openai.py` | Deterministic chat/compress/HITL tool scripts |
| `support/stub_mcp.py` | Write/hang/fail MCP for HITL |
| Langfuse (prod-like) | Observability for `@real`; local NDJSON `ScenarioTrace` on fail |

Credentials stay at the edge (`api` / LiveKit → `mcp_headers_from_sealed`). `TurnService` only sees `mcp_headers`.

---

## Promotion ladder

### Gate 0 — unit (already)

Pure fold / HITL claim / resume edges with fakes. Fast. No OpenSearch requirement.
Not a substitute for e2e.

### Gate 1 — `@mock` runtime wiring (required before any real model spend)

**Stack:** real API process + OpenSearch (`*_qa_$RUN_ID`) + mock OpenAI as
`OPENROUTER_BASE_URL` + stub MCP + sealed MCP keys + empty `SESSION_DATA_DIR`.

**Proves:** workers, refresh races, compress single-shot (no prior F4 merge),
ledger/memory isolation, HITL pause/resume/TTL/auth, no local session-file leaks.

**Asserts:** hard and deterministic. Tool paths are **scripted** by the mock
(`[WRITE]`, summarizer sniff, hang/fail). That is intentional — Gate 1 answers
“does the harness obey the protocol?”, not “does the model choose the tool?”.

**Entry:** `behave --tags=@mock` (or domain folders) with `-D llm=mock`.

**Exit criteria:** all hard asserts green; dump NDJSON + latest checkpoint on fail.

### Gate 2 — `@real` model + tool trajectory (this is the real-model tool-call gate)

**Stack:** same API/OpenSearch/stub-MCP, but harness LLM points at **live OpenRouter**.
Behave: `-D llm=real -D model=<openrouter-id>` matching `OPENROUTER_MODEL`.

**First case shape** (controlled `World` seed → one or few turns):

1. Seed precision fact via `World.seed_ledger` (not via the model).
2. User asks for that fact; system prompt / tools make `ledger_get` the obvious move.
3. **Hard expect:** trajectory includes `ledger_get` (and/or required local tools);
   ledger value unchanged; checkpoint eventually `complete` (poll — async worker);
   reply non-empty (soft); no session-file leaks.
4. Trace: Langfuse generation must show non-empty `tool_calls` when expect requires tools.
   Local `ScenarioTrace` records turn/tool/hitl for failure artifacts.

**Later Gate 2 expansions (in order):**

| Slice | What |
|---|---|
| Read tools | `ledger_get`, KB list/retrieve when seeded |
| Write + HITL | real model proposes MCP write → pause → approve/reject (stub MCP still) |
| Compress soak | overflow with `middle_n: 4`; F4 non-empty only; no byte-exact text |
| Multi-turn | window fill; ledger survives; no invented MCP server names |
| Flake policy | `run.repeats` + `pass_threshold` by `@risk-*` (read softer than write) |

**Tag failures:** `wiring` (harness/OpenSearch/HITL) vs `model` (wrong/missing tools, bad args).
Only `wiring` blocks Gate 1 regression; `model` blocks model/config promotion.

**Exit criteria:** required tool trajectories pass on the declared model; Langfuse
shows tool calls; no mock fingerprint in replies.

### Gate 3 — graded quality (AgentEvals / OpenEvals / DeepEval)

Hard trajectory (Gate 2) only answers "did the required tools fire?". Graded
quality answers "were the tool choices / args / final answer *good enough*?".

**Not setup.** `World` / Behave / OpenSearch stay ours. These libraries only
**score** an exported trace after the run.

| Library | Use here | Avoid for |
|---|---|---|
| **AgentEvals** (LangChain) | Tool-trajectory matchers / LLM-as-judge on tool choice + order; first pick for agent tool quality | Session create, seeding, HITL resume |
| **OpenEvals** (LangChain) | General LLM-as-judge rubrics on final reply / faithfulness when tools were not the point | Replacing Gate 2 hard `required_tools` |
| **DeepEval** | Broader metrics / custom metrics / suite dashboards if we want richer reports later | World lifecycle; must not become the runner |

**Wiring (already sketched):**

1. Gate 2 run completes → `ScenarioTrace` (+ Langfuse) holds turns/tools.
2. Export via `ScenarioTrace.as_openai_messages()` (and/or Langfuse generations).
3. Score with AgentEvals trajectory / judge against `expect.rubric` ids from the YAML case.
4. Soft vs hard: start as **report-only** (`@eval`); promote selected rubrics to
   blocking once stable on the pinned model (`run.pass_threshold`).

**Entry:** only after Gate 2 hard trajectory is green on the same case + model.

**Exit criteria:** chosen rubrics pass at threshold for `@risk-read`; write/destructive
rubrics either pass or stay report-only until calibrated. Failures tagged `model`
(quality) vs `eval-flake` (judge instability — raise temperature/repeats, do not
blindly block wiring).

### Gate 4 — pre-production / staging soak

**Stack:** staging harness + staging OpenSearch + real OpenRouter + **staging MCP**
(or allowlisted stub still for destructive tools). Same Behave tags `@real`,
narrower `@risk-write` / `@risk-destructive` allowlist. Gate 3 `@eval` on a
subset of staging traces.

**Adds:**

- CI job: Gate 1 on every PR; Gate 2 nightly / on release candidate with budget cap;
  Gate 3 on release candidate (or nightly) with spend cap for judge calls.
- Artifact pack on fail: Behave log, `artifacts/traces/*.ndjson`, Langfuse trace URL,
  eval scorecard, latest checkpoint doc id, `OPENROUTER_MODEL`, git sha.
- Config drift check: refuse `@real` if `OPENROUTER_BASE_URL` looks like mock host/port.

**Exit criteria:** Gate 1 green on the build; Gate 2 green on the pinned model;
Gate 3 blocking rubrics green (or explicitly waived); no open `wiring` failures;
HITL write path exercised at least once against staging MCP policy.

### Gate 5 — production confidence


Not a full Behave barrage against prod user traffic.

| Mechanism | Role |
|---|---|
| Deploy only builds that passed Gate 1 (+ Gate 2/3 for model bumps) | Promotion rule |
| Canary / shadow: synthetic `@real` read-only case on prod-like config | Smoke after deploy |
| Langfuse monitors: tool-call rate, HITL pause rate, error rate, latency | Ongoing |
| Kill switch: revert `OPENROUTER_MODEL` / feature flags | Incident |

Destructive MCP remains confirm-gated (`approval_mode=confirm`) in prod; e2e never
auto-approves destructive tools without an explicit `@risk-destructive` case and human policy.

---

## What each layer asserts

| Concern | Gate 1 `@mock` | Gate 2 `@real` | Gate 3 `@eval` | Gate 4 staging |
|---|---|---|---|---|
| Session create / middle_n | hard | hard | n/a | hard |
| Compress overflow / single-shot | hard (sniff prior empty) | soft text; hard non-empty + ledger | optional judge on F4 usefulness | same |
| Ledger API roundtrip | hard | hard | n/a | hard |
| Model called `ledger_get` | n/a (scripted or N/A) | **hard trajectory** | AgentEvals trajectory grade | hard |
| Tool args / choice quality | n/a | presence/order only | **AgentEvals / OpenEvals judge** | blocking subset |
| HITL pause/resume/TTL/auth | hard (scripted `[WRITE]`) | hard when case asks model to write | n/a (wiring) | staging MCP |
| Checkpoint after turn | poll to `complete` | poll to `complete` | n/a | poll |
| No local session files | hard | hard | n/a | hard |
| Reply prose | ignore / scripted | soft non-empty | OpenEvals / DeepEval rubrics | soft + eval |

---

## How to run (intent)

```bash
# Gate 1 — harness must use mock OpenAI
cd agent/tests/e2e
PYTHONPATH=../.. .venv/bin/behave --tags=@mock \
  -D llm=mock -D base_url=http://127.0.0.1:8001

# Gate 2 — harness must use live OpenRouter + matching model
PYTHONPATH=../.. .venv/bin/behave --tags=@real \
  -D llm=real -D model=openai/gpt-4o-mini \
  -D base_url=http://127.0.0.1:8001
```

Model slot for declarative cases:

```yaml
# agent/tests/e2e/scenarios/cases/*.yaml
run:
  llm: real
  model: openai/gpt-4o-mini   # must match harness OPENROUTER_MODEL
```

Before claiming a Gate 2 pass, spot-check Langfuse: generation has `tool_calls`,
reply is not `ok turn N`.

---

## Near-term work (ordered)

1. ~~**Guardrail:** `@real` fails fast on mock `OPENROUTER_BASE_URL` / `ok turn N`.~~
2. ~~**First real case:** `real_ledger_smoke` with hard `ledger_get` trajectory.~~
3. ~~**Real write+HITL case** on stub MCP (model must pause; step approves).~~
4. **Gate 3 eval skeleton:** AgentEvals (trajectory + judge) first; OpenEvals for reply
   rubrics; DeepEval only if we want a richer report suite — all via
   `ScenarioTrace.as_openai_messages()`, tag `@eval`, start report-only.
5. **CI split:** PR = `@mock`; scheduled/release = `@real`; RC = `@eval` with spend cap.
6. **Staging pack** + Langfuse URL + eval scorecard on failure.

---

## Out of scope (for now)

- Voice / Realtime / TTS e2e
- Replacing `features/hitl` mock streams with YAML duplicates
- Using DeepEval/AgentEvals/OpenEvals as world/setup or as a Gate 2 hard substitute
- Byte-exact F4 equality under `@real`
- Prod traffic replay as the primary gate
