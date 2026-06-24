from sera.evolve.mine import failure_signature, build_evidence_bundle, Cluster
from sera.eval.evaluate import TraceRecord
from sera.eval.judge import Judgment
from sera.research.run import RunResult, Trace
from sera.eval.tasks import Task

def rec(tid, score, tags, tool_calls=3):
    return TraceRecord(Task(tid, "Q", ("k",), "in"),
                       RunResult("r", Trace(1, tool_calls, [], [], {})),
                       Judgment(score, score >= 0.7, list(tags), {}))

def test_passing_record_has_no_signature():
    assert failure_signature(rec("a", 0.9, [])) is None

def test_signature_uses_primary_tag_and_causal_status():
    assert failure_signature(rec("a", 0.4, ["weak_source"], 5)) == ("weak_source", "agent", "weak_source")
    assert failure_signature(rec("b", 0.4, ["shallow_coverage"], 0)) == ("shallow_coverage", "setup", "shallow_coverage")

def test_bundle_clusters_and_ranks_by_support():
    records = [rec("a", 0.4, ["weak_source"]), rec("b", 0.4, ["weak_source"]),
               rec("c", 0.4, ["shallow_coverage"]), rec("d", 0.9, [])]
    bundle = build_evidence_bundle(records)
    assert isinstance(bundle[0], Cluster)
    assert bundle[0].mechanism == "weak_source" and bundle[0].support == 2
    assert sorted(bundle[0].examples) == ["a", "b"]
    assert bundle[1].support == 1
