#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_VENV="$REPO_ROOT/../.venv/bin/python"

if [[ -x "$WORKSPACE_VENV" ]]; then
  PY_BIN="$WORKSPACE_VENV"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY_BIN="$REPO_ROOT/.venv/bin/python"
else
  PY_BIN="$(command -v python3)"
fi

cd "$REPO_ROOT"
exec "$PY_BIN" "$SCRIPT_DIR/run_all_and_generate_report.py" "$@"
