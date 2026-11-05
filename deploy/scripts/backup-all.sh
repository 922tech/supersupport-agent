#!/usr/bin/env bash
# Run OpenSearch (selected indexes) + Postgres backups into BACKUPS_DIR.
set -euo pipefail

export BACKUP_STAMP="${BACKUP_STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"
export BACKUPS_DIR="${BACKUPS_DIR:-/backups}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${BACKUPS_DIR}/opensearch" "${BACKUPS_DIR}/postgres"
"${SCRIPT_DIR}/backup-opensearch.sh"
"${SCRIPT_DIR}/backup-postgres.sh"

echo "==> All backups stamped ${BACKUP_STAMP} under ${BACKUPS_DIR}"
ls -la "${BACKUPS_DIR}/opensearch/${BACKUP_STAMP}" 2>/dev/null || true
ls -la "${BACKUPS_DIR}/postgres/${BACKUP_STAMP}" 2>/dev/null || true
