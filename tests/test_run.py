from sera.research.run import run_research, RunResult, Trace
from sera.harness.h0 import initial_harness


def make_runner(calls):
    def runner(question, harness, model, tools):
        calls.append(question)
        return RunResult(report=f"REPORT for {question}",
                         trace=Trace(2, 5, ["q1"], ["https://s"], {"report.md": "x"}))
    return runner


def test_run_uses_injected_runner(tmp_path):
    calls = []
    res = run_research("q1", "What is X?", initial_harness(), model=None, tools=[],
                       cache_dir=tmp_path, runner=make_runner(calls))
    assert res.report == "REPORT for What is X?"
    assert res.trace.num_subagents == 2
    assert calls == ["What is X?"]


def test_run_is_cached_by_harness_and_question(tmp_path):
    calls = []
    runner = make_runner(calls)
    h = initial_harness()
    run_research("q1", "What is X?", h, model=None, tools=[], cache_dir=tmp_path, runner=runner)
    run_research("q1", "What is X?", h, model=None, tools=[], cache_dir=tmp_path, runner=runner)
    assert len(calls) == 1  # second call served from cache
