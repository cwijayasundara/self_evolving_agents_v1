from sera.evolve.validate import accept, merge_accepted
from sera.evolve.propose import HarnessEdit
from sera.harness.h0 import initial_harness

def test_acceptance_rule():
    assert accept(1, 0) is True       # improves in, holds ho
    assert accept(0, 1) is True       # holds in, improves ho
    assert accept(0, 0) is False      # no improvement
    assert accept(2, -1) is False     # degrades ho
    assert accept(-1, 3) is False     # degrades in

def test_merge_applies_nonconflicting_and_skips_conflicts():
    h = initial_harness()
    edits = [HarnessEdit("delegation_instruction", "D", {}),
             HarnessEdit("search_strategy_instruction", "S", {}),
             HarnessEdit("delegation_instruction", "D2", {})]  # conflict, skipped
    merged = merge_accepted(h, edits)
    assert merged.delegation_instruction == "D"
    assert merged.search_strategy_instruction == "S"
