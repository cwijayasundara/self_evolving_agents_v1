#!/usr/bin/env python3
"""Run sera without relying on the editable install.

Usage:
    python main.py run "What caused the 2008 financial crisis?"
    python main.py eval --split in --mock
    python main.py evolve --rounds 2 --proposals 3

This is a hidden-flag-proof alternative to the `sera` console script: it puts
`src/` on sys.path directly (located relative to this file, so it works from any
working directory) instead of depending on the editable `.pth` that macOS keeps
re-marking as hidden. See the macOS troubleshooting note in the README.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sera.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
