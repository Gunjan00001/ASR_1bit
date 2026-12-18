#!/usr/bin/env bash
# One-command local launcher: install deps/weights if needed, then start the app.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  cat <<'MSG'
Usage: ./start.sh [run_streaming_app.py options]

One command: creates .venv (if missing), fetches missing model weights (if
missing), then starts the local ASR service. Default URL:
  http://127.0.0.1:7860/app

Common options:
  --port 7860          HTTP port (default 7860)
  --host 127.0.0.1     bind address (use 0.0.0.0 to expose on LAN)
  --device auto        auto | cuda | cpu
  --log-level warning  uvicorn log level
MSG
  exit 0
fi

if [ ! -x .venv/bin/python ]; then
  scripts/install_local.sh
fi

# If the clone omitted Git LFS objects (or weights were not fetched), check file
# sizes quickly and download missing profiles from the GitHub release.
NEED_FETCH=0
for d in ffn2bit strategy_a ffn2bit_robust ffn2bit_robust_v2 ffn2bit_robust_v3 strategy_a_robust; do
  f="deploy/models/$d/model_packed.safetensors"
  if [ ! -s "$f" ] || [ "$(stat -c '%s' "$f" 2>/dev/null || echo 0)" -lt 500000000 ]; then
    NEED_FETCH=1
    break
  fi
done
if [ "$NEED_FETCH" -eq 1 ]; then
  .venv/bin/python scripts/fetch_models.py --all
fi

PORT="${ASR_PORT:-7860}"
_prev=""
for _arg in "$@"; do
  if [ "$_prev" = "--port" ]; then PORT="$_arg"; fi
  case "$_arg" in --port=*) PORT="${_arg#--port=}" ;; esac
  _prev="$_arg"
done
echo "Open http://127.0.0.1:${PORT}/app (or / for the research demo). Ctrl-C to stop."
exec .venv/bin/python scripts/run_streaming_app.py "$@"
