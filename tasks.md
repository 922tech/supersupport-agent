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

