#!/usr/bin/env bash
# Start the FastAPI backend for the React UI.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x runtime/python/bin/python ]]; then
  PYTHON=runtime/python/bin/python
elif [[ -x venv/bin/python ]]; then
  PYTHON=venv/bin/python
else
  echo "Python environment not found." >&2
  echo "Set it up first: ./installer/prepare-runtime.sh venv" >&2
  exit 1
fi

if [[ ! -d web/dist ]]; then
  echo "React build not found: web/dist" >&2
  echo "Build it first: (cd web && npm install && npm run build)" >&2
  echo "API only: http://${WEBUI_HOST:-127.0.0.1}:${WEBUI_PORT:-8000}/api/health" >&2
fi

exec "$PYTHON" -m webapi "$@"
