# tests/test_h0.py
from sera.harness.h0 import initial_harness
from sera.harness.schema import Harness, SURFACES

def test_h0_is_valid_harness():
    h = initial_harness()
    assert isinstance(h, Harness)
    for s in SURFACES:
        assert isinstance(getattr(h, s), str) and getattr(h, s).strip()
    assert h.runtime_policy["max_subagents"] >= 1

def test_h0_hash_stable_across_calls():
    assert initial_harness().harness_hash() == initial_harness().harness_hash()
