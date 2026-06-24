import pytest
from sera.eval.judge import parse_judgment, build_judge_prompt, judge_report, Judgment
from sera.eval.tasks import Task
from sera.research.run import RunResult, Trace
from sera.model import make_fake_model

TASK = Task("in1", "What is X?", ("point a", "point b"), "in")
RESULT = RunResult("a report", Trace(2, 5, [], ["https://s"], {}))

def test_parse_clamps_and_filters_tags():
    raw = '{"score": 1.4, "failure_tags": ["weak_source", "bogus"], "evidence": {"weak_source": "x"}}'
    j = parse_judgment(raw, threshold=0.7)
    assert j.score == 1.0 and j.passed is True
    assert j.failure_tags == ["weak_source"]

def test_parse_below_threshold_fails():
    j = parse_judgment('{"score": 0.5, "failure_tags": ["shallow_coverage"]}', threshold=0.7)
    assert j.passed is False

def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_judgment("not json", threshold=0.7)

def test_prompt_includes_key_points_and_report():
    p = build_judge_prompt(TASK, RESULT)
    assert "point a" in p and "a report" in p

def test_judge_report_uses_model():
    model = make_fake_model(['{"score": 0.9, "failure_tags": []}'])
    j = judge_report(TASK, RESULT, model=model, threshold=0.7)
    assert isinstance(j, Judgment) and j.passed is True

def test_parse_handles_json_wrapped_in_prose():
    raw = ('Here is my judgment: '
           '{"score": 0.8, "failure_tags": ["weak_source"], "evidence": {"weak_source": "blog"}} '
           'Note: see {table 2} for more.')
    j = parse_judgment(raw, threshold=0.7)
    assert j.score == 0.8 and j.passed is True
    assert j.failure_tags == ["weak_source"]
    assert j.evidence == {"weak_source": "blog"}
