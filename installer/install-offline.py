#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility wrapper for `install.py verify`.

Works from the source checkout and from the root of an extracted offline bundle.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANDIDATES = (
    HERE / "install.py",
    HERE / "app" / "installer" / "install.py",
    HERE / "installer" / "install.py",
)
SCRIPT = next((path for path in CANDIDATES if path.is_file()), None)
if SCRIPT is None:
    raise SystemExit(f"install.py not found near {HERE}")

args = sys.argv[1:]
if not any(arg == "--bundle" or arg.startswith("--bundle=") for arg in args):
    default_bundle = HERE.parent if (HERE / "install.py").is_file() else HERE
    args += ["--bundle", str(default_bundle)]

raise SystemExit(subprocess.call([sys.executable, str(SCRIPT), "verify", *args]))
