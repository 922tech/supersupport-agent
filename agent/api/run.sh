#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PORT="${HARNESS_PORT:-8001}"
exec uvicorn api.main:app --host 127.0.0.1 --port "$PORT" --reload
