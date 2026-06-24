from sera.harness.schema import Harness, SURFACES

def _h(**over):
    base = {s: f"text-{s}" for s in SURFACES}
    base["runtime_policy"] = {"max_subagents": 3, "tool_calls_per_subagent": 8,
                              "max_results": 8, "recursion_limit": 50}
    base.update(over)
    return Harness(**base)

def test_roundtrip():
    h = _h()
    assert Harness.from_dict(h.to_dict()) == h

def test_hash_is_stable_and_sensitive():
    h1 = _h()
    h2 = _h()
    h3 = _h(delegation_instruction="different")
    assert h1.harness_hash() == h2.harness_hash()
    assert h1.harness_hash() != h3.harness_hash()
    assert len(h1.harness_hash()) == 12
