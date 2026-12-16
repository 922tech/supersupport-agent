# SuperSupport deployment

Docker Compose stack for:

| Service | Role |
|---------|------|
| `opensearch` | History, checkpoints, KB, mem0  |
| `postgres` | Nest/Prisma (`user_sessions`, `intro_calls`) |
| `app` | One image: Vite UI + Nest + harness (mem0 → OpenSearch) |
| `livekit` | Open-source LiveKit SFU for live voice (room tokens + agent dispatch) |

The azm compose at `azm-back-new/docker/docker-compose-local.yml` is **not** modified.

## Quick start

```bash
cd deploy
cp .env.example .env
# set OPENROUTER_API_KEY (and proxy if needed)

# Host requirement (OpenSearch)
sudo sysctl -w vm.max_map_count=262144

docker compose up -d --build
```

- UI: `http://localhost:8080`
- Nest: `http://localhost:3002` (WS `/voice`)
- OpenSearch: `http://localhost:1201` (admin / `OPENSEARCH_PASSWORD`)

Optional dashboards: `docker compose --profile dashboards up -d`


## LiveKit

Self-hosted [LiveKit Server](https://docs.livekit.io/home/self-hosting/deployment/) (Apache 2.0) — not Cloud-only.

- Config: `deploy/livekit.yaml` (RTC ports; no secrets in git)
- Keys: `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET` in `.env` (passed as `--keys`)
- Browser URL: `LIVEKIT_URL` (e.g. `ws://127.0.0.1:7880` or `wss://live.example.com`)
- Nest API URL inside compose: `LIVEKIT_API_URL=http://livekit:7880`
- Agent worker still runs separately: `agent/livekit_agent/run.sh` with the same keys and `LIVEKIT_URL`

Replace `devkey`/`secret` for any real deployment. Multi-node / HA needs Redis — see LiveKit docs.

## Backups (selected indexes only)

**Included OpenSearch indexes**

- `supersupport_history`
- `supersupport_checkpoints`
- `supersupport_kb`
- `mem0_memories`
- `mem0migrations`

Security / audit / kibana / top_queries indexes are **not** backed up.

```bash
# Writes into deploy/backups/{opensearch,postgres}/<stamp>/
# This directory is a volume mount — never baked into the image build.
docker compose --profile tools run --rm backup
```

To snapshot the **currently running host OpenSearch** (port 1201) without the compose OS:

```bash
OPENSEARCH_HOST=127.0.0.1 OPENSEARCH_PORT=1201 \
OPENSEARCH_PASSWORD=infini_ggg_foow_OS_01 \
BACKUPS_DIR=./backups \
./scripts/backup-opensearch.sh

POSTGRES_HOST=127.0.0.1 POSTGRES_PASSWORD=1234 \
BACKUPS_DIR=./backups \
./scripts/backup-postgres.sh
```

## Seed from volumes

```bash
# After backups exist under ./backups
docker compose --profile tools run --rm seed

# Or auto-seed when the app container starts:
SEED_ON_START=1 docker compose up -d app
```

Pick a stamp: `SEED_STAMP=20261021T120000Z docker compose --profile tools run --rm seed`

## Image

### Harness API only

`deploy/Dockerfile.harness` — FastAPI/uvicorn harness (no Vite, no Nest).
Defaults to `FROM azm-python-ci` and reuses that venv as a package cache.

```bash
cd support_agent
make harness
# standalone (no CI image):
make harness PYTHON_CI_IMAGE=python:3.13-slim-bookworm
```

Optional: `DOCKER_REGISTRY`, `APT_MIRROR`, `PIP_INDEX_URL`, `PYTHON_CI_IMAGE`.

### All-in-one app

`deploy/Dockerfile` (compose still references `Dockerfile.app`) builds frontend + Nest + harness. Context is the repo root; root `.dockerignore` excludes `.venv`, `node_modules`, and `deploy/backups/**`.

## Mem0

Harness configures mem0 with `provider: opensearch` against `OPENSEARCH_MEM0_INDEX` (default `mem0_memories`), same as local `.env`. In compose, `OPENSEARCH_HOST=opensearch`.
