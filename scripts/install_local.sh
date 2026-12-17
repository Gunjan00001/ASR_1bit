#!/usr/bin/env bash
# Local install for the one-bit streaming ASR service.
#
#   scripts/install_local.sh                 # venv + deps + fetch weights
#   scripts/install_local.sh --no-models     # skip the weight download
#
# Requires Python >= 3.11 (3.12 recommended). GPU is optional; the service
# falls back to CPU with --device auto.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
FETCH_ARG=()
for arg in "$@"; do
  case "$arg" in
    --no-models) FETCH_ARG=(--skip) ;;
    *) FETCH_ARG+=("$arg") ;;
  esac
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: $PYTHON not found (set PYTHON=...)" >&2
  exit 1
fi
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit(f"Python >= 3.11 required, found {sys.version.split()[0]}")
PY

if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[serve]"
python - <<'PY'
import fastapi, torch, transformers, soundfile
print(f"installed: python {__import__('sys').version.split()[0]}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, fastapi {fastapi.__version__}, "
      f"cuda_available={torch.cuda.is_available()}")
PY

if [ "${#FETCH_ARG[@]}" -gt 0 ] && [ "${FETCH_ARG[0]:-}" = "--skip" ]; then
  echo "skipping weight download"
else
  .venv/bin/python scripts/fetch_models.py "${FETCH_ARG[@]}"
fi

cat <<'EOF'
Install complete.

  start:  .venv/bin/python scripts/run_streaming_app.py --host 127.0.0.1 --port 7860 --device auto
  check:  curl -s http://127.0.0.1:7860/api/health
  docs:   deploy/local_service.md
EOF
