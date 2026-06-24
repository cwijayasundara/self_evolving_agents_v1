from sera.harness.registry import save_harness, load_harness, append_audit
from sera.harness.h0 import initial_harness

def test_save_load_roundtrip(tmp_path):
    h = initial_harness()
    p = save_harness(h, 0, tmp_path)
    assert p.name == "h0.json"
    assert load_harness(p) == h

def test_append_audit_writes_jsonl(tmp_path):
    append_audit({"round": 0, "decision": "accept"}, tmp_path)
    append_audit({"round": 0, "decision": "reject"}, tmp_path)
    lines = (tmp_path / "lineage" / "audit.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
