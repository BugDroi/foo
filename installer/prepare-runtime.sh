#!/usr/bin/env bash
# Compatibility wrapper: `install.py runtime`.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON=python
fi

exec "$PYTHON" install.py runtime "$@"
