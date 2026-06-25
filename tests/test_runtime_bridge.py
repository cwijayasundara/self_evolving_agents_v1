from sera.evolve.runtime import log_runtime_failure, load_runtime_records
from sera.evolve.mine import build_evidence_bundle
from sera.eval.judge import Judgment


def test_log_skips_passing_and_records_failures(tmp_path):
    log_runtime_failure(tmp_path, task_id="q1", question="What is X?",
                        judgment=Judgment(score=0.9, passed=True, failure_tags=[]),
                        tool_calls=4)
    log_runtime_failure(tmp_path, task_id="q2", question="What is Y?",
                        judgment=Judgment(score=0.3, passed=False,
                                          failure_tags=["shallow_coverage"]),
                        tool_calls=2)
    records = load_runtime_records(tmp_path)
    assert [r.task.id for r in records] == ["q2"]          # only the failure is kept
    assert records[0].judgment.failure_tags == ["shallow_coverage"]
    assert records[0].result.trace.tool_calls == 2


def test_loaded_records_are_minable_by_evidence_bundle(tmp_path):
    for i in range(2):
        log_runtime_failure(tmp_path, task_id=f"q{i}", question="q",
                            judgment=Judgment(score=0.2, passed=False,
                                              failure_tags=["weak_source"]),
                            tool_calls=3)
    bundle = build_evidence_bundle(load_runtime_records(tmp_path))
    assert bundle and bundle[0].support == 2               # two failures cluster together
    assert "weak_source" in bundle[0].signature


def test_load_missing_returns_empty(tmp_path):
    assert load_runtime_records(tmp_path) == []
