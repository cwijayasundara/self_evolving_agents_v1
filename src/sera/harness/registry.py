import json
from pathlib import Path

from sera.harness.schema import Harness


def _lineage_dir(runs_dir: Path) -> Path:
    d = runs_dir / "lineage"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_harness(h: Harness, round_idx: int, runs_dir: Path) -> Path:
    path = _lineage_dir(runs_dir) / f"h{round_idx}.json"
    path.write_text(json.dumps(h.to_dict(), indent=2, sort_keys=True))
    return path


def load_harness(path: Path) -> Harness:
    return Harness.from_dict(json.loads(Path(path).read_text()))


def append_audit(record: dict, runs_dir: Path) -> None:
    path = _lineage_dir(runs_dir) / "audit.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
