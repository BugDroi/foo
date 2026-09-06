#!/usr/bin/env python3
"""Verify an extracted offline bundle without accessing the network."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    sums = bundle / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit(f"Missing checksum file: {sums}")

    errors = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = bundle / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
        elif digest(path) != expected:
            errors.append(f"changed: {relative}")
    if errors:
        raise SystemExit("Offline bundle verification failed:\n- " + "\n- ".join(errors))

    runtime = bundle / "runtime" / "python"
    if not runtime.is_dir():
        raise SystemExit(f"Missing bundled runtime: {runtime}")
    print(f"Offline bundle verified: {bundle}")


if __name__ == "__main__":
    main()
