#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:-$ROOT/build/runtime/linux-x86_64-cpu}"
PYTHON="${PYTHON:-python3}"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "This script must run on Linux x86_64." >&2
  exit 1
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite existing runtime: $OUTPUT" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"
"$PYTHON" -m venv "$OUTPUT"
"$OUTPUT/bin/python" -m pip install --upgrade --no-cache-dir -r "$ROOT/installer/requirements.lock"
echo "Runtime prepared: $OUTPUT"
