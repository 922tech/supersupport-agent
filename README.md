# SuperSupport

Voice-to-voice online support agent (push-to-talk for now).

## Flow

`panel (hold mic)` → `NestJS WS` → `OpenRouter` STT → `harness` (LangGraph + OpenSearch history + memory tools) → reply.

OpenRouter calls go through HTTP proxy `http://127.0.0.1:1085`. Local harness is called directly (proxy returns 502 for loopback).

## Layout

```
app/web     React + Tailwind + shadcn-style UI (push-to-talk)
app/api     NestJS BFF (WS /voice, OpenRouter, harness client)
agent/api   FastAPI harness HTTP
agent/harness  LangGraph v1 (single respond node)
agent/kb    knowledge base (later)
data/       scraped site content for KB
```

## Setup

Use Node 22 (`nvm use 22`).

```bash
# Nest
cd app/api
cp .env.example .env   # set OPENROUTER_API_KEY
npm install

# Panel
cd ../web
npm install

# Harness
cd ../../agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt
```

## Run (3 terminals)

```bash
# 1) harness :8000
cd agent && source .venv/bin/activate
export PYTHONPATH=$PWD
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 2) nest :3002  (3001 often taken)
cd app/api && npm run start:dev
# or: npx nest build && node dist/main.js

# 3) panel :5173
cd app/web && npm run dev
```

Open http://127.0.0.1:5173 → **Connect** → hold the button → speak → release.

## Env (`app/api/.env`)

| Key | Example |
|-----|---------|
| `PORT` | `3002` |
| `OPENROUTER_API_KEY` | `sk-or-v1-...` |
| `OPENROUTER_MODEL` | `openai/gpt-audio-mini` |
| `HTTP_PROXY` | `http://127.0.0.1:1085` |
| `HARNESS_HTTP_URL` | `http://127.0.0.1:8000` |

Panel WS defaults to `ws://localhost:3002/voice` (`VITE_VOICE_WS_URL` to override).


## Harness

- History: OpenSearch `supersupport_history` (index auto-created on startup; embeddings omitted for now).
- Session memory: `USER.md` / `AGENT.md` via `memory_edit` / `memory_read` in `agent/harness/tools.py`.
- Context budgets: `agent/harness/context.py` + `config.py`.
- Honcho LTM: deferred.
