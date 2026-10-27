#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate
set -a
# shellcheck disable=SC1091
source "$ROOT/.env"
set +a
export OPENAI_API_KEY="${OPENAI_API_KEY:-${OPENAI_API_TOKEN:-}}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Agent WS must hit LiveKit directly — do not tunnel via HTTP_PROXY
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
exec python -m livekit_agent.agent start
