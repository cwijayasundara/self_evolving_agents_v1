# tests/test_evaluate.py
from sera.eval.evaluate import evaluate, SplitResult, TraceRecord
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.model import make_fake_model
from sera.harness.h0 import initial_harness

TASKS = [Task("a", "Qa", ("k",), "in"), Task("b", "Qb", ("k",), "in")]

def runner(question, harness, model, tools):
    return RunResult(f"report {question}", Trace(1, 2, [], [], {}))

def test_evaluate_counts_passes(tmp_path):
    # judge passes 'a', fails 'b'
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}',
                             '{"score": 0.4, "failure_tags": ["shallow_coverage"]}'])
    res = evaluate(initial_harness(), TASKS, model=model, tools=[],
                   cache_dir=tmp_path, threshold=0.7, runner=runner)
    assert isinstance(res, SplitResult)
    assert res.total == 2 and res.passed == 1
    assert len(res.records) == 2
