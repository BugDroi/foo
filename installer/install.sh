#!/usr/bin/env bash
# Compatibility wrapper: all installation logic lives in install.py.
set -euo pipefail
cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "Python3 not found. Please install it manually." >&2
  exit 1
fi

exec "$PY" install.py "$@"
