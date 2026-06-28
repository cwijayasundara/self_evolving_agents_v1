import types

from sera.research.run import (
    run_research, RunResult, Trace, _extract_trace, _extract_report,
    _stream_with_progress,
)
from sera.harness.h0 import initial_harness


class _AI:
    """Minimal stand-in for a langgraph AI message with tool calls."""
    type = "ai"

    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


def test_stream_surfaces_subagent_activity():
    """Regression: a subagent's own tool calls must show as live progress.

    deepagents runs each subagent as a subgraph. With a plain
    stream_mode="values" loop the subagent's web_search/fetch_page calls
    never surface, so the run looks hung for the entire (slow) subagent
    execution. Streaming with subgraphs=True fixes that.
    """
    delegate = _AI(tool_calls=[{"name": "task", "args": {"description": "sub q"}}])
    sub_search = _AI(tool_calls=[{"name": "web_search_tool", "args": {"query": "subprime 2008"}}])
    final_parent = _AI(content="done")
    events = [
        ((), {"messages": [delegate]}),
        (("researcher:abc",), {"messages": [sub_search]}),
        ((), {"messages": [delegate, final_parent]}),
    ]

    class FakeAgent:
        def stream(self, inp, config, stream_mode, subgraphs):
            assert subgraphs is True and stream_mode == "values"
            yield from events

    lines = []
    out = _stream_with_progress(FakeAgent(), {"messages": []}, {}, lines.append)
    text = "\n".join(lines)

    assert "delegating subagent: sub q" in text
    assert "subprime 2008" in text  # subagent activity is now visible
    # The final parent state (not a subgraph snapshot) is returned for extraction.
    assert out == {"messages": [delegate, final_parent]}


def test_stream_returns_last_parent_state_on_graph_recursion_limit():
    partial_parent = _AI(content="partial report")

    class FakeAgent:
        def stream(self, inp, config, stream_mode, subgraphs):
            from langgraph.errors import GraphRecursionError
            yield (), {"messages": [partial_parent]}
            raise GraphRecursionError("recursion limit reached")

    lines = []
    out = _stream_with_progress(FakeAgent(), {"messages": []}, {}, lines.append)

    assert out["messages"] == [partial_parent]
    assert out["__sera_incomplete_reason"] == "recursion_limit"
    assert any("recursion limit" in line for line in lines)


def test_stream_returns_last_parent_state_on_timeout():
    parent = _AI(content="partial report")
    calls = iter([0.0, 2.0])

    class FakeAgent:
        def stream(self, inp, config, stream_mode, subgraphs):
            yield (), {"messages": [parent]}

    lines = []
    out = _stream_with_progress(
        FakeAgent(), {"messages": []}, {}, lines.append,
        timeout_seconds=1.0, clock=lambda: next(calls),
    )

    assert out["messages"] == [parent]
    assert out["__sera_incomplete_reason"] == "timeout"
    assert any("time limit" in line for line in lines)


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


def test_incomplete_run_result_is_not_cached(tmp_path):
    calls = []

    def runner(question, harness, model, tools):
        calls.append(question)
        return RunResult(report=f"partial {len(calls)}", trace=Trace(), complete=False)

    h = initial_harness()
    first = run_research("q1", "What is X?", h, model=None, tools=[],
                         cache_dir=tmp_path, runner=runner)
    second = run_research("q1", "What is X?", h, model=None, tools=[],
                          cache_dir=tmp_path, runner=runner)

    assert first.report == "partial 1"
    assert second.report == "partial 2"
    assert len(calls) == 2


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


def test_extract_report_handles_leading_slash_path():
    """Regression: deepagents writes files under absolute-style keys ('/report.md').

    Looking up the bare 'report.md' key misses, so the run returned the lead
    agent's chat summary ("The report has been written to /report.md…") instead
    of the full report the agent actually produced.
    """
    out = {
        "files": {
            "/2008_research.md": {"content": "notes"},
            "/report.md": {"content": "# Full Report\n\nThe complete cited report body."},
        },
        "messages": [_AI(content="The report has been written to `/report.md`. Summary: blah.")],
    }
    report = _extract_report(out, out["messages"])
    assert report == "# Full Report\n\nThe complete cited report body."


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
