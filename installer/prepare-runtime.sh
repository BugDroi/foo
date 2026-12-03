#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:-$ROOT/build/runtime/linux-x86_64-cpu}"
PYTHON="${PYTHON:-python3}"
LOCK="$ROOT/installer/requirements.lock"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "This script must run on Linux x86_64." >&2
  exit 1
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite existing runtime: $OUTPUT" >&2
  exit 1
fi
if [[ ! -f "$LOCK" ]]; then
  echo "Requirements lock not found: $LOCK" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"
"$PYTHON" -m venv "$OUTPUT"
PIP=("$OUTPUT/bin/python" -m pip)
"${PIP[@]}" install --upgrade --no-cache-dir pip setuptools wheel

# The lock pins +cpu builds, which are published on the PyTorch CPU index only.
TORCH_PINS=()
while IFS= read -r line; do
  TORCH_PINS+=("$line")
done < <(grep -iE '^(torch|torchvision|torchaudio)==' "$LOCK")

REMAINING="$(mktemp)"
trap 'rm -f "$REMAINING"' EXIT
grep -viE '^(torch|torchvision|torchaudio)==' "$LOCK" > "$REMAINING"
# openai-clip imports pkg_resources, which setuptools 81+ no longer provides.
echo "setuptools<81" >> "$REMAINING"

if [[ ${#TORCH_PINS[@]} -gt 0 ]]; then
  "${PIP[@]}" install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "${TORCH_PINS[@]}"
fi
"${PIP[@]}" install --no-cache-dir -r "$REMAINING"

echo "Runtime prepared: $OUTPUT"
