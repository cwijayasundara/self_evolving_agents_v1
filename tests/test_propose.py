import pytest
from sera.evolve.propose import (HarnessEdit, apply_edit, parse_edit,
                                  build_proposer_prompt, parallel_propose)
from sera.evolve.mine import Cluster
from sera.harness.h0 import initial_harness
from sera.model import make_fake_model

def test_apply_edit_replaces_one_surface():
    h = initial_harness()
    h2 = apply_edit(h, HarnessEdit("delegation_instruction", "NEW RULE", {"x": 1}))
    assert h2.delegation_instruction == "NEW RULE"
    assert h2.lead_system_prompt == h.lead_system_prompt
    assert h2 is not h

def test_apply_edit_rejects_unknown_surface():
    with pytest.raises(ValueError):
        apply_edit(initial_harness(), HarnessEdit("bogus", "x", {}))

def test_parse_edit_rejects_unknown_surface():
    with pytest.raises(ValueError):
        parse_edit('{"surface": "bogus", "new_value": "x", "audit": {}}')

def test_proposer_prompt_mentions_top_mechanism():
    bundle = [Cluster(("weak_source", "agent", "weak_source"), 3, "weak_source", ["a"])]
    p = build_proposer_prompt(initial_harness(), bundle, avoid=[])
    assert "weak_source" in p

def test_parse_edit_handles_prose_wrapped_json():
    raw = ('Sure, here is the edit: '
           '{"surface": "delegation_instruction", "new_value": "Split clearly.", "audit": {"target": "x"}} '
           'Let me know if {anything} else.')
    edit = parse_edit(raw)
    assert edit.surface == "delegation_instruction"
    assert edit.new_value == "Split clearly."
    assert edit.audit == {"target": "x"}

def test_parallel_propose_dedupes_by_surface():
    edits = [
        '{"surface": "search_strategy_instruction", "new_value": "A", "audit": {}}',
        '{"surface": "search_strategy_instruction", "new_value": "B", "audit": {}}',
        '{"surface": "delegation_instruction", "new_value": "C", "audit": {}}',
    ]
    model = make_fake_model(edits)
    bundle = [Cluster(("weak_source", "agent", "weak_source"), 1, "weak_source", ["a"])]
    out = parallel_propose(initial_harness(), bundle, model=model, k=3)
    surfaces = [e.surface for e in out]
    assert surfaces == ["search_strategy_instruction", "delegation_instruction"]
