#!/usr/bin/env bash
set -euo pipefail

# Unified 4xB300 Quantized-Base LoRA SFT & 2+2 Split-RL entrypoint.
# Defaults to safe Dry-Run (AGENTS.md Rule 2). Pass --launch to execute SFT.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="$(cd "$SCRIPT_DIR/../lib" && pwd)"

if [[ -f "$LIB_DIR/_core.sh" ]]; then
  # shellcheck source=../lib/_core.sh
  source "$LIB_DIR/_core.sh"
fi
if [[ -f "$LIB_DIR/hw_b300.sh" ]]; then
  # shellcheck source=../lib/hw_b300.sh
  source "$LIB_DIR/hw_b300.sh"
  verify_te_sm103_preflight
fi

PY_BIN="${PYTHON_BIN:-python3}"
exec "$PY_BIN" "$SCRIPT_DIR/launcher.py" "$@"
