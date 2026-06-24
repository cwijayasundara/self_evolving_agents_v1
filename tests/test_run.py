import types

from sera.research.run import run_research, RunResult, Trace, _extract_trace, _extract_report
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


def test_extract_trace_handles_dict_and_object_tool_calls():
    # Message 1: tool_calls as plain dicts
    class FakeMsg:
        def __init__(self, tool_calls):
            self.tool_calls = tool_calls

    msg_dict = FakeMsg([
        {"name": "web_search_tool", "args": {"query": "q"}},
        {"name": "task", "args": {}},
    ])

    # Message 2: tool_calls as attribute-style objects (SimpleNamespace)
    msg_obj = FakeMsg([
        types.SimpleNamespace(name="fetch_page_tool", args={"url": "https://example.com"}),
    ])

    trace = _extract_trace({}, [msg_dict, msg_obj])

    assert trace.tool_calls == 3
    assert trace.num_subagents == 1
    assert trace.queries == ["q"]
    assert "https://example.com" in trace.sources


def test_extract_report_and_trace_on_deepagents_shape():
    """Regression: deepagents returns FileData dicts, not plain strings."""
    class FakeMsg:
        def __init__(self, tool_calls):
            self.content = ""
            self.tool_calls = tool_calls

    msg = FakeMsg([
        {"name": "task", "args": {}},
        {"name": "web_search_tool", "args": {"query": "q"}},
    ])

    out = {
        "files": {
            "report.md": {"content": "# Final Report\n...", "encoding": "utf-8"},
        },
        "messages": [msg],
    }

    report = _extract_report(out, out["messages"])
    assert isinstance(report, str), f"expected str, got {type(report)}"
    assert report == "# Final Report\n..."

    trace = _extract_trace(out, out["messages"])
    assert trace.files["report.md"] == "# Final Report\n..."
    assert isinstance(trace.files["report.md"], str)
    assert trace.tool_calls == 2
    assert trace.num_subagents == 1
    assert trace.queries == ["q"]
