#!/usr/bin/env bash
# Dump Nest/Prisma Postgres database (supersupport).
set -euo pipefail

HOST="${POSTGRES_HOST:-postgres}"
PORT="${POSTGRES_PORT:-5432}"
USER="${POSTGRES_USER:-postgres}"
PASS="${POSTGRES_PASSWORD:-1234}"
DB="${POSTGRES_DB:-supersupport}"
OUT="${BACKUPS_DIR:-/backups}/postgres"
STAMP="${BACKUP_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
DEST="${OUT}/${STAMP}"
PG_IMAGE="${POSTGRES_DUMP_IMAGE:-postgres:17-alpine}"

mkdir -p "${DEST}"
export PGPASSWORD="${PASS}"

echo "==> Postgres backup → ${DEST}/${DB}.dump"

dump_with_docker() {
  local fmt="$1"
  local outfile="$2"
  local base
  base="$(basename "${outfile}")"
  if [[ "${HOST}" == "127.0.0.1" || "${HOST}" == "localhost" ]]; then
    docker run --rm --network host \
      -e PGPASSWORD="${PASS}" \
      -v "${DEST}:/out" \
      "${PG_IMAGE}" \
      pg_dump -h "${HOST}" -p "${PORT}" -U "${USER}" -d "${DB}" \
        --format="${fmt}" --file="/out/${base}"
  else
    # Inside compose network (backup/seed service).
    docker run --rm --network "${COMPOSE_NETWORK:-supersupport_supersupport}" \
      -e PGPASSWORD="${PASS}" \
      -v "${DEST}:/out" \
      "${PG_IMAGE}" \
      pg_dump -h "${HOST}" -p "${PORT}" -U "${USER}" -d "${DB}" \
        --format="${fmt}" --file="/out/${base}"
  fi
}

run_dump() {
  local fmt="$1"
  local out="$2"
  if command -v pg_dump >/dev/null 2>&1; then
    if pg_dump -h "${HOST}" -p "${PORT}" -U "${USER}" -d "${DB}" \
      --format="${fmt}" --file="${out}" 2>/tmp/pg_dump.err; then
      return 0
    fi
    if grep -qi "version mismatch" /tmp/pg_dump.err 2>/dev/null; then
      echo "    local pg_dump version mismatch — using ${PG_IMAGE}"
    else
      cat /tmp/pg_dump.err >&2
      return 1
    fi
  fi
  if ! command -v docker >/dev/null 2>&1; then
    echo "pg_dump unavailable and docker not found" >&2
    return 1
  fi
  dump_with_docker "${fmt}" "${out}"
}

run_dump custom "${DEST}/${DB}.dump"
run_dump plain "${DEST}/${DB}.sql"

echo "${STAMP}" > "${OUT}/latest"
echo "==> Postgres backup done (${STAMP})"
