"""Bridge: persist real `sera run` self-verify failures as records the evolve
loop can mine. Live failures tell the proposer WHAT to fix; the held-out
acceptance gate still decides what is KEPT — so real traffic drives procedural
learning *through* the gate, not around it.
"""
import json
from pathlib import Path
from types import SimpleNamespace

from sera.eval.judge import Judgment


def runtime_records_path(runs_dir) -> Path:
    return Path(runs_dir) / "records" / "runtime.jsonl"


def log_runtime_failure(runs_dir, *, task_id, question, judgment, tool_calls) -> None:
    """Append a failing runtime judgment. Passing reports are not recorded."""
    if judgment.passed:
        return
    path = runtime_records_path(runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"id": task_id, "question": question, "score": judgment.score,
              "failure_tags": list(judgment.failure_tags), "tool_calls": tool_calls}
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def load_runtime_records(runs_dir) -> list:
    """Reconstruct lightweight records shaped for `build_evidence_bundle`
    (each exposes .task.id, .judgment, .result.trace.tool_calls)."""
    path = runtime_records_path(runs_dir)
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        records.append(SimpleNamespace(
            task=SimpleNamespace(id=d["id"], question=d.get("question", "")),
            judgment=Judgment(score=d.get("score", 0.0), passed=False,
                              failure_tags=list(d.get("failure_tags", []))),
            result=SimpleNamespace(trace=SimpleNamespace(tool_calls=d.get("tool_calls", 0))),
        ))
    return records
