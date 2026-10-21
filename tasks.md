# SuperSupport Tasks

- [x] [TASK-001] **Voice PTT panel + Nest + OpenRouter STT**
  - **Goal:** Hold-to-talk mic → Nest → OpenRouter audio→text → harness reply in UI.
  - **Scope:** `app/web`, `app/api`, `agent/api` stub.
  - **E2E Verification:** Hold mic, see transcript + reply in panel.

- [x] [TASK-002] **Harness v1: one-node LangGraph**
  - **Goal:** Single respond node + system prompt via OpenRouter.
  - **Scope:** `agent/harness/*`, `agent/api/*`.
  - **E2E Verification:** `POST /v1/turn` in-character reply.

- [x] [TASK-003] **OpenSearch history (app creates index) + sessionId**
  - **Goal:** Canonical turn history in OpenSearch `supersupport_history`; app ensures index on startup; knn field sized for `openai/text-embedding-3-small` (1536); store empty vectors for now. Nest/panel pass `sessionId`.
  - **Scope:** `agent/harness/repos/history.py`, embeddings, config; API + Nest + panel.
  - **E2E Verification:** Fresh deploy creates index; two turns same session stored; second turn uses prior context.

- [x] [TASK-004] **Context assembler with module budgets**
  - **Goal:** Assemble context per README budgets; LTM/Honcho skipped for now.
  - **Scope:** `agent/harness/context.py`, config budgets.
  - **E2E Verification:** Multi-turn session still answers; turns work without LTM.

- [x] [TASK-005] **Memory files + all tools in tools.py**
  - **Goal:** USER.md/AGENT.md + `memory_edit` (+ helpers) as decorated tools in one file; over-cap errors to model.
  - **Scope:** `agent/harness/tools.py`, memory repo, graph tool loop; prompts only in `prompts.py`.
  - **E2E Verification:** append/patch/MEMORY_TOO_LONG; tools reviewable in `tools.py`.

- [-] [TASK-006] **Honcho long-term memory**
  - **Goal:** Deferred — decide later. Do not implement now.
  - **Scope:** `agent/harness/repos/ltm.py`, LTM tool (stub only).
  - **E2E Verification:** n/a until revived.

## Conventions

- Harness LLM prompts: `agent/harness/prompts.py` only.
- Harness tools: `agent/harness/tools.py` only (decorated functions).
- AGENTS.md OOP/SOLID; all read/write via repos.
- OpenSearch index created by the app (not manual ops scripts).

- [x] [TASK-007] **ContextManager + AgentState context modules**
  - **Goal:** Model session context modules on `AgentState`; encapsulate assemble/budget/LLM-message build in `ContextManager` (replace side `ContextAssembler`).
  - **Scope:** `agent/harness/state.py`, `agent/harness/context.py` (or `context_manager.py`), `agent/harness/graph.py`, harness README.
  - **E2E Verification:** Multi-turn `/v1/turn` still works; state carries modular context fields after assemble.

- [x] [TASK-008] **tiktoken via harness/utils.py**
  - **Goal:** Count/truncate tokens with tiktoken (logic from azm token_utils, no license header) in `harness/utils.py`; ContextManager budgets use it.
  - **Scope:** `agent/harness/utils.py`, `token_budget.py` or callers, `requirements.txt`.
  - **E2E Verification:** Context build still works; truncate respects token counts.

- [x] [TASK-009] **Knowledge base ingest + retrieve_kb tool**
  - **Goal:** Ingest `data/*.md` via Ingestor (parse_md → title chunker → overlap → embed+metadata into OpenSearch). Retriever supports metadata OR full-text OR knn (any one suffices). Tool `retrieve_kb` in tools.py. Ingest script present but not run here.
  - **Scope:** `agent/kb/*`, `agent/bin/title_chunker` (gitignored), `agent/scripts/ingest_kb.py`, harness tools/config/env.
  - **E2E Verification:** Unit-level: parse/chunk/overlap without full embed run; index mapping ensure_ready; retrieve_kb registered. Full ingest left to operator script.

- [x] [TASK-010] **Shared OpenAI embedding client**
  - **Goal:** Replace ad-hoc httpx OpenRouter embed calls with one OpenAI-compatible client; Retriever + KB Embedder use it.
  - **Scope:** `agent/kb/embedding_client.py` (or harness), `kb/retriever.py`, `kb/embedder.py`.
  - **E2E Verification:** Import/compile; retriever `_embed_query` delegates to client.

- [x] [TASK-011] **Multi-session picker in panel (localStorage)**
  - **Goal:** Persist a list of sessions in localStorage; UI to create/select like ChatGPT; active sessionId wired to Nest/harness.
  - **Scope:** `app/web/src/voice/sessions.ts`, `usePushToTalk.ts`, `App.tsx`.
  - **E2E Verification:** New chat creates entry; switch sessions changes active id; list survives reload.

- [x] [TASK-012] **TTS reply stream to panel**
  - **Goal:** After harness text reply, Nest synthesizes speech with gpt-audio-mini (stream) and sends audio over WS; panel plays it.
  - **Scope:** `app/api` OpenRouterService + VoiceGateway; `app/web` playback + speaking status.
  - **E2E Verification:** After a turn, status goes speaking and audio plays (or binary frames arrive).

- [x] [TASK-013] **Chat history API + panel transcript**
  - **Goal:** Harness exposes session history; Nest proxies; panel loads and shows full chat for the active session.
  - **Scope:** `agent/api` GET `/v1/sessions/{id}/history`; Nest `HistoryController`; `app/web` message list.
  - **E2E Verification:** Switch session shows prior turns; new turns append in the chat UI.

- [x] [TASK-014] **search_session tool**
  - **Goal:** Agent can full-text search the current session's OpenSearch history when older turns fall outside the context window.
  - **Scope:** `HistoryRepository.search_session`, `tools.search_session`, prompts.
  - **E2E Verification:** Tool returns ranked hits for a known phrase in an existing session.

- [x] [TASK-015] **list_pages KB tool**
  - **Goal:** Agent can list KB page_name + description; for ClientServe.ai questions with thin context, use list_pages and/or retrieve_kb (parallel ok).
  - **Scope:** `kb/retriever.list_pages`, `tools.list_pages`, prompts.
  - **E2E Verification:** list_pages returns ingested pages; ALL_TOOLS includes list_pages.

- [x] [TASK-016] **Prompt memory guidance + Langfuse**
  - **Goal:** System prompt teaches durable memory_edit; context always injects USER.md/AGENT.md; Langfuse from env on harness + Nest.
  - **Scope:** `prompts.py`, `context.py`, `observability.py`, Nest `LangfuseService` + gateway spans; `.env` keys.
  - **E2E Verification:** Empty memory blocks still present in LLM messages; Nest logs Langfuse enabled; harness handler constructs.

- [x] [TASK-017] **Background mem0 LTM every 3 uninterrupted turns**
  - **Goal:** Queue + worker thread; enqueue every 3 successful turns; reset streak on interrupt; inter-session via hardcoded LTM_USER_ID.
  - **Scope:** `ltm_worker.py`, `turn.py`, mem0 user_id, Nest interrupted flag.
  - **E2E Verification:** 3 turns enqueue one job; interrupted resets streak.

- [x] [TASK-018] **End-of-turn structured answer judge**
  - **Goal:** After the agent draft, judge with `z-ai/glm-5.3` (approve/reject + improvements); revise once on reject.
  - **Scope:** `judge.py`, `JUDGE_PROMPT` / `REVISE_PROMPT`, graph `_apply_judge`, `OPENROUTER_JUDGE_MODEL`.
  - **E2E Verification:** Stream shows Reviewing/Improving status; approved answers pass through; rejects get a revision.


- [x] [TASK-019] **Context floors F0–F6 (prefix-friendly assembly)**
  - **Goal:** Rebuild `to_llm_messages` so order is F0 system → F1 USER.md/AGENT.md → F3 start Human/AI → F4 compressed note → F5 middle+tail Human/AI → F6 LTM+datetime → roof `user_text`. History as real messages (not system text dumps). LTM/datetime stay late for prefix cache. Live ReAct / `ALL_TOOLS` unchanged.
  - **Scope:** `agent/harness/context.py` (optionally pair→message helpers); Langfuse `record_turn_context` still logs modules.
  - **E2E Verification:** Multi-turn session: logged LLM messages include start+middle as Human/AI before current user; LTM appears after history; tail-only bug gone.

- [x] [TASK-020] **History: tool calls + full outputs; replay stubs with refs**
  - **Goal:** Persist tool calls and full tool outputs in OpenSearch history. In-turn tool loop still sees full outputs. On later-turn context rebuild, inject tool calls + short output refs only (not full bodies). `search_session` can retrieve full prior tool outputs (query and/or `ref=`).
  - **Scope:** `agent/harness/repos/history.py` (role/metadata for tool rows), `turn.py` / graph turn-end persistence from `messages`, `context.py` replay projection, `tools.search_session` (+ prompts if needed).
  - **E2E Verification:** Turn with `retrieve_kb`: live loop unchanged; next turn prompt has stub ref not KB dump; `search_session` returns that tool output.

- [x] [TASK-021] **Append-only checkpoint repo (latest per session)**
  - **Goal:** Append a new checkpoint document each turn (no upsert/update). Fields: `session_id`, `turn_index`, `updated_at`, modules, `was_compressed`, optional last reply. Read path: filter by `session_id`, sort `updated_at`/`turn_index` desc, `size: 1`. Index ensured by app. Not LangGraph multi-checkpointer API — just multiversion rows + latest query.
  - **Scope:** `agent/harness/repos/checkpoint.py`, `clients.py`, `config.py`, `agent/.env` (`OPENSEARCH_CHECKPOINT_INDEX`).
  - **E2E Verification:** Two turns → two docs for same session; `get_latest(session_id)` returns the newer one.

- [x] [TASK-022] **Checkpoint outbox worker (non-blocking)**
  - **Goal:** After successful turn (same event/outbox style as LTM), enqueue checkpoint write; reply/TTS never wait on it. Best-effort load on next `ContextManager.build` (history still rebuilt from OpenSearch).
  - **Scope:** checkpoint worker (mirror `ltm_worker.py`), `turn.py` enqueue, `context.py` optional load.
  - **E2E Verification:** Turn latency unaffected; checkpoint appears shortly after turn; process restart still has last snapshot in OS.

- [x] [TASK-023] **Smoke: floors + tool refs + checkpoint**
  - **Goal:** End-to-end check of TASK-019–022 + TASK-024 together.
  - **Scope:** manual/scripted harness turn(s) + OpenSearch inspection / Langfuse message list.
  - **E2E Verification:** Floor order OK; tool stub+ref on replay; search hits tool output; checkpoint appended (latest readable); history+Langfuse flush not on hot path; no JIT changes.

<!-- Deferred (not scheduled): JIT tool loader; LLM middle summarizer; provider cache-boundary markers -->

- [x] [TASK-024] **Outbox history persist; non-blocking Langfuse**
  - **Goal:** Stop blocking the turn return on OpenSearch history writes. Enqueue history persist (user/assistant + tool rows) on a background worker (same pattern as LTM/checkpoint); avoid request-thread `refresh=True`. Langfuse SDK already exports concurrently — remove per-turn `flush_langfuse()` await in `langfuse_turn` finally (keep optional shutdown flush). Live callback spans during the turn stay as-is.
  - **Scope:** `turn.py`, history repo refresh policy, history outbox worker, `observability.py` (drop hot-path flush).
  - **E2E Verification:** Turn returns before history index completes; history appears shortly after; Langfuse traces still show up without per-turn flush wait; worker failures do not fail the user reply.
