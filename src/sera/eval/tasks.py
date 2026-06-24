import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    key_points: tuple
    split: str


def load_tasks(data_dir: Path) -> list:
    rows = json.loads((Path(data_dir) / "tasks.json").read_text())
    return [Task(r["id"], r["question"], tuple(r["key_points"]), r["split"]) for r in rows]


def split(tasks: list, name: str) -> list:
    return [t for t in tasks if t.split == name]
