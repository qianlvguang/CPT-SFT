#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="$(cd "$SCRIPT_DIR/../lib" && pwd)"

# shellcheck source=../lib/_core.sh
source "$LIB_DIR/_core.sh"
# shellcheck source=../lib/hw_b300.sh
source "$LIB_DIR/hw_b300.sh"

verify_te_sm103_preflight
PY_BIN="${PYTHON_BIN:-python3}"
exec "$PY_BIN" "$SCRIPT_DIR/launcher.py" "$@"
