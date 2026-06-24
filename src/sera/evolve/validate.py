from sera.evolve.propose import apply_edit
from sera.harness.schema import Harness


def accept(delta_in: int, delta_ho: int) -> bool:
    return delta_in >= 0 and delta_ho >= 0 and max(delta_in, delta_ho) > 0


def merge_accepted(harness, edits) -> Harness:
    used = set()
    merged = harness
    for edit in edits:
        if edit.surface in used:
            continue
        used.add(edit.surface)
        merged = apply_edit(merged, edit)
    return merged
