#!/usr/bin/env bash
# Launcher for the SNC Gradio UI.
# Works both in this source checkout and in an extracted offline bundle.
set -euo pipefail
cd "$(dirname "$0")"

# Prefer the bundled runtime, then the local development venv.
if [[ -x runtime/python/bin/python ]]; then
  PYTHON=runtime/python/bin/python
elif [[ -x venv/bin/python ]]; then
  PYTHON=venv/bin/python
else
  echo "Python environment not found." >&2
  echo "Set it up first: ./installer/prepare-runtime.sh venv" >&2
  exit 1
fi

# Use bundled CLIP weights when present; otherwise clip downloads them on first use.
if [[ -f models/clip/ViT-B-32.pt ]]; then
  export SNC_CLIP_MODEL="$PWD/models/clip/ViT-B-32.pt"
fi

APP=gradio-ui.py
if [[ -f app/gradio-ui.py ]]; then
  APP=app/gradio-ui.py
fi

exec "$PYTHON" "$APP" "$@"
