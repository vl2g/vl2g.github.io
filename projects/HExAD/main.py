#!/usr/bin/env python3
"""Compatibility launcher for the HExAD OCR command-line interface."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hexad_ocr.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
