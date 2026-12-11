#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility wrapper for `install.py bundle`."""

from __future__ import annotations

import sys
from pathlib import Path

INSTALLER = Path(__file__).resolve().parent
sys.path.insert(0, str(INSTALLER))

from install import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["bundle", *sys.argv[1:]]))
