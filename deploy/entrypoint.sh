#!/usr/bin/env bash
set -euo pipefail

echo "==> SuperSupport app entrypoint"

# Wait for Postgres if DATABASE_URL is set
if [[ -n "${DATABASE_URL:-}" ]]; then
  echo "    waiting for postgres..."
  python3 - <<'PY'
import os, time, urllib.parse
from urllib.parse import urlparse
u = urlparse(os.environ["DATABASE_URL"])
host, port = u.hostname or "postgres", u.port or 5432
import socket
for _ in range(60):
    try:
        with socket.create_connection((host, port), timeout=2):
            print("    postgres up")
            break
    except OSError:
        time.sleep(2)
else:
    raise SystemExit("postgres not reachable")
PY
  echo "    prisma migrate deploy"
  (cd /app/api && npx prisma migrate deploy) || {
    echo "    prisma migrate failed — continuing (DB may already be seeded)"
  }
fi

# Wait for OpenSearch (mem0 / history)
if [[ -n "${OPENSEARCH_HOST:-}" ]]; then
  echo "    waiting for opensearch ${OPENSEARCH_HOST}:${OPENSEARCH_PORT:-9201}..."
  for i in $(seq 1 60); do
    if curl -sf -u "${OPENSEARCH_USER:-admin}:${OPENSEARCH_PASSWORD:-}" \
      "http://${OPENSEARCH_HOST}:${OPENSEARCH_PORT:-9201}" >/dev/null; then
      echo "    opensearch up"
      break
    fi
    sleep 2
  done
fi

mkdir -p "${SESSION_DATA_DIR:-/data/sessions}"

# Optional: seed from mounted /backups when SEED_ON_START=1
if [[ "${SEED_ON_START:-0}" == "1" ]]; then
  echo "    SEED_ON_START=1 → running seed-from-volumes.sh"
  BACKUPS_DIR="${BACKUPS_DIR:-/backups}" /app/deploy/scripts/seed-from-volumes.sh || true
fi

echo "    starting harness (uvicorn :8000)"
cd /app/agent
/app/agent/.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 &
HARNESS_PID=$!

echo "    starting nest (:${PORT:-3002})"
cd /app/api
node dist/src/main.js &
NEST_PID=$!

echo "    starting nginx (:80)"
nginx -g 'daemon off;' &
NGINX_PID=$!

term() {
  echo "==> shutting down"
  kill "${NEST_PID}" "${HARNESS_PID}" "${NGINX_PID}" 2>/dev/null || true
  wait || true
}
trap term SIGTERM SIGINT

# Exit if any child dies
while true; do
  for pid in "${HARNESS_PID}" "${NEST_PID}" "${NGINX_PID}"; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "==> process ${pid} exited"
      term
      exit 1
    fi
  done
  sleep 2
done
