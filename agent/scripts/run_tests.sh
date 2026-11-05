#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -x .venv/bin/pytest ]]; then
  exec .venv/bin/pytest "$@"
fi
# Fallback when pip cannot install pytest into the venv
export PYTHONPATH="$ROOT/.venv/lib/python3.11/site-packages:${PYTHONPATH:-}"
exec python3 -m pytest "$@"
