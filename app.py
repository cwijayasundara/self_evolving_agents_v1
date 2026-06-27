#!/usr/bin/env python3
"""Python-file entry point for the self-evolving research agent.

Run examples:
    python app.py run "What caused the 2008 financial crisis?" --mock
    python app.py eval --split in --mock
    python app.py run-and-evolve "What is happening with SpaceX?" --rounds 1

The application logic stays in `src/sera`; this file only bootstraps imports and
delegates to the CLI so users do not need the installed `sera` console script.
"""

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    repo_root = Path(__file__).resolve().parent
    src_path = str(repo_root / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def run(argv=None) -> int:
    _ensure_src_on_path()
    from sera.cli import main

    return main(argv)


if __name__ == "__main__":
    raise SystemExit(run())
