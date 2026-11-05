# SuperSupport

Voice-to-voice online support agent (push-to-talk for now).

## Flow

`panel (hold mic)` → `NestJS WS` → `OpenRouter` STT → `harness` (LangGraph + OpenSearch history + memory tools) → reply.

## Layout

```
app/web     React + Tailwind + shadcn-style UI (push-to-talk)
app/api     NestJS BFF (WS /voice, OpenRouter, harness client)
agent/api   FastAPI harness HTTP
agent/harness  LangGraph v1 (single respond node)
agent/kb    knowledge base (later)
data/       scraped site content for KB
```

- History: OpenSearch `supersupport_history` (index auto-created on startup; embeddings omitted for now).
- Session memory: `USER.md` / `AGENT.md` via `memory_edit` / `memory_read` in `agent/harness/tools.py`.
- Context budgets: `agent/harness/context.py` + `config.py`.
- Honcho LTM: deferred.
eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyX2lkIjoidXNlci1lcmluIiwibmFtZSI6IkVyaW4iLCJz
  dWIiOiJ1c2VyLWVyaW4iLCJpYXQiOjE3OTMxMDQ2NDgsImV4cCI6MTgyNDY0MDY0OH0.WfjhS
  P8VIzJ2Sav8VfGe8PFM3NGkxdtNgQ2fCY2qtno