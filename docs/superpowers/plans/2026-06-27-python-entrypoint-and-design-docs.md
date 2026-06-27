# Python Entrypoint And Design Docs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the app runnable through a normal Python file and document the combined Self-Harness plus continual-learning design.

**Architecture:** Keep all application behavior in `src/sera`. Add `app.py` as a thin import bootstrapper that delegates to `sera.cli.main`, then update `README.md` to describe the use case, resources, modular structure, and testing commands.

**Tech Stack:** Python, pytest, existing `sera` package, existing mock backend.

---

### Task 1: Python File Entrypoint

**Files:**
- Create: `app.py`
- Modify: `tests/test_cli.py`

- [x] **Step 1: Write the failing test**

```python
import app

def test_app_py_exposes_python_file_entrypoint(capsys):
    rc = app.run(["eval", "--split", "in", "--mock"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "passed" in out.lower()
```

- [x] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py::test_app_py_exposes_python_file_entrypoint -q`

Expected: FAIL with `ModuleNotFoundError: No module named 'app'`.

- [x] **Step 3: Write minimal implementation**

```python
#!/usr/bin/env python3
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
```

- [x] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_cli.py::test_app_py_exposes_python_file_entrypoint -q`

Expected: PASS.

### Task 2: README Update

**Files:**
- Modify: `README.md`

- [x] **Step 1: Document primary execution path**

Use `python app.py ...` examples for offline runs, live runs, evaluation, evolution,
and memory.

- [x] **Step 2: Document design proposal and use case**

Add the self-improving market and technology research analyst use case and the
gated continual-learning architecture.

- [x] **Step 3: Document resources and testing**

List the Self-Harness paper, reference repo, local design spec, modules, tests,
and dependencies used. Add exact offline and live test commands.

### Task 3: Verification

**Files:**
- Verify: `app.py`
- Verify: `README.md`
- Verify: `tests/test_cli.py`

- [x] **Step 1: Run targeted CLI tests**

Run: `uv run pytest tests/test_cli.py -q`

Expected: PASS.

- [x] **Step 2: Run app smoke checks**

Run: `python app.py eval --split in --mock`

Expected: prints a pass count.

Run: `python app.py run "What is the Python GIL?" --mock --quiet`

Expected: prints a non-empty report.
