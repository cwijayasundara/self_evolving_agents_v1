from pathlib import Path
from sera.eval.tasks import load_tasks, split, Task

def test_load_and_split():
    tasks = load_tasks(Path("data"))
    assert all(isinstance(t, Task) for t in tasks)
    assert all(t.split in ("in", "out") for t in tasks)
    assert all(t.key_points for t in tasks)
    in_tasks = split(tasks, "in")
    out_tasks = split(tasks, "out")
    assert len(in_tasks) >= 4 and len(out_tasks) >= 3
    assert {t.id for t in in_tasks}.isdisjoint({t.id for t in out_tasks})
