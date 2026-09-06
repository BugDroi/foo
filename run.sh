#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SNC_CLIP_MODEL="$PWD/models/clip/ViT-B-32.pt"
exec "./runtime/python/bin/python" app/gradio-ui.py "$@"
