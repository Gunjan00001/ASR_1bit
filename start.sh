#!/usr/bin/env bash
# Convenience entry point: ./start.sh [run_streaming_app.py options]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/scripts/run_local.sh" "$@"
