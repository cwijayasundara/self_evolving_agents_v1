import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sera.harness.schema import Harness


@dataclass
class Trace:
    num_subagents: int = 0
    tool_calls: int = 0
    queries: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    files: dict = field(default_factory=dict)


@dataclass
class RunResult:
    report: str
    trace: Trace
    complete: bool = True


def _cache_path(cache_dir: Path, harness: Harness, question_id: str) -> Path:
    d = cache_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{harness.harness_hash()}-{question_id}.json"


def run_research(question_id, question, harness, *, model, tools, cache_dir, runner=None,
                 progress=None, verify=False, threshold=0.7, memory=None,
                 runs_dir=None, timeout_seconds: float | None = None) -> RunResult:
    path = _cache_path(cache_dir, harness, question_id)
    if path.exists():
        if progress:
            progress(f"(cached) {path.name}")
        raw = json.loads(path.read_text())
        return RunResult(report=raw["report"], trace=Trace(**raw["trace"]),
                         complete=raw.get("complete", True))
    context = memory.recall_block() if memory is not None else ""
    if context and progress:
        progress(f"  ⟐ recalled {len(memory.prefs())} memory item(s)")
    on_judgment = None
    if runs_dir is not None:
        def on_judgment(judgment, result):  # log real failures for `evolve` to mine
            from sera.evolve.runtime import log_runtime_failure
            if not judgment.passed and progress:
                progress(f"  ⤳ logged runtime failure for evolve ({question_id})")
            log_runtime_failure(runs_dir, task_id=question_id, question=question,
                                judgment=judgment, tool_calls=result.trace.tool_calls)
    if runner is None:
        result = deepagents_runner(question, harness, model, tools, progress=progress,
                                   verify=verify, threshold=threshold, context=context,
                                   on_judgment=on_judgment,
                                   timeout_seconds=timeout_seconds)
    else:
        result = runner(question, harness, model, tools)
    if result.complete:
        path.write_text(json.dumps({"report": result.report, "trace": asdict(result.trace),
                                    "complete": result.complete}))
    return result


def deepagents_runner(question, harness, model, tools, *, progress=None,
                      verify=False, threshold=0.7, max_retries=1, context="",
                      on_judgment=None, timeout_seconds: float | None = None) -> RunResult:
    from sera.harness.builder import build_research_agent

    agent = build_research_agent(harness, model=model, tools=tools)
    config = {"recursion_limit": harness.runtime_policy["recursion_limit"]}

    def run_once(state):
        if progress is None and timeout_seconds is None:
            return agent.invoke(state, config=config)
        stream_progress = progress if progress is not None else (lambda _msg: None)
        return _stream_with_progress(agent, state, config, stream_progress,
                                     timeout_seconds=timeout_seconds)

    # Memory context (instance facts/preferences) is prepended to the first turn;
    # the bare `question` is kept for the verify rubric so the self-check stays on-topic.
    content = f"{context}\n\n{question}" if context else question
    out = run_once({"messages": [{"role": "user", "content": content}]})
    if verify and not _incomplete_reason(out):
        out = _verify_and_revise(out, question, model=model, threshold=threshold,
                                 max_retries=max_retries, revise=run_once, progress=progress,
                                 on_judgment=on_judgment)
    messages = out.get("messages", [])
    report = _extract_report(out, messages)
    trace = _extract_trace(out, messages)
    return RunResult(report=report, trace=trace, complete=not _incomplete_reason(out))


def _incomplete_reason(out: dict) -> str | None:
    reason = out.get("__sera_incomplete_reason")
    return reason if isinstance(reason, str) else None


def _verify_and_revise(out, question, *, model, threshold, max_retries, revise,
                       progress=None, on_judgment=None) -> dict:
    """Grade the current report against a self-generated rubric; if it falls short,
    ask the agent to revise (up to `max_retries` times). `revise(state) -> out` runs
    the agent on an augmented state. `on_judgment(judgment, result)`, if given, is
    called with each computed judgment (used to log real failures for evolve).
    Verification never aborts a run: any failure to generate a rubric or judge
    degrades to returning the report as-is."""
    from sera.eval.judge import judge_report
    from sera.research.verify import RubricTask, build_revision_instruction, generate_rubric

    for _ in range(max_retries):
        messages = out.get("messages", [])
        result = RunResult(report=_extract_report(out, messages),
                           trace=_extract_trace(out, messages))
        try:
            rubric = generate_rubric(question, model)
            judgment = judge_report(RubricTask(question, tuple(rubric)), result,
                                    model=model, threshold=threshold)
        except Exception:  # rubric/judge failure must not break the run
            break
        if on_judgment is not None:
            on_judgment(judgment, result)
        if judgment.passed:
            if progress:
                progress(f"  ✓ self-check: scored {judgment.score:.2f} ≥ {threshold:.2f}")
            break
        if progress:
            progress(f"  ⟳ self-check: scored {judgment.score:.2f} < {threshold:.2f}; revising…")
        instruction = build_revision_instruction(question, rubric, judgment)
        state = {"messages": list(messages) + [{"role": "user", "content": instruction}],
                 "files": out.get("files", {})}
        try:
            out = revise(state)
        except Exception as e:  # revision failure must not discard the original report
            if progress:
                progress(f"  ! self-check revision failed: {type(e).__name__}; using draft report")
            break
    return out


def _is_graph_recursion_error(exc: Exception) -> bool:
    return type(exc).__name__ == "GraphRecursionError"


def _stream_with_progress(agent, inp, config, progress, *, timeout_seconds: float | None = None,
                          clock=None) -> dict:
    """Stream parent + subagent activity live, returning the final parent state.

    deepagents runs each subagent (the `task` tool) as a nested subgraph. A
    plain stream_mode="values" loop only sees the parent graph, so it emits
    nothing for the entire duration a subagent is working — which is where all
    the searching and fetching happens. The run then looks hung right after the
    "delegating subagent" line. Streaming with subgraphs=True surfaces each
    subagent's own tool calls so progress keeps flowing.

    Each subgraph carries its own growing message list under a distinct
    namespace tuple, so `seen` is tracked per namespace. Only the root
    namespace (()) is the authoritative final state used for report extraction.
    """
    out, seen = {}, {}
    clock = clock or time.monotonic
    deadline = None if timeout_seconds is None else clock() + timeout_seconds
    progress("starting research…")
    try:
        for ns, snapshot in agent.stream(inp, config=config, stream_mode="values", subgraphs=True):
            if ns == ():
                out = snapshot
            messages = snapshot.get("messages", [])
            start = seen.get(ns, 0)
            for m in messages[start:]:
                _emit_progress(m, progress, indent=bool(ns))
            seen[ns] = len(messages)
            if deadline is not None and clock() >= deadline and out:
                progress("  ! time limit reached; using the latest partial report")
                out["__sera_incomplete_reason"] = "timeout"
                return out
    except Exception as e:
        if _is_graph_recursion_error(e) and out:
            progress("  ! recursion limit reached; using the latest partial report")
            out["__sera_incomplete_reason"] = "recursion_limit"
            return out
        raise
    return out


def _emit_progress(message, progress, *, indent=False) -> None:
    """Translate a newly produced agent message into a one-line progress note.

    `indent` nests the line a level deeper to mark subagent-internal activity.
    """
    pad = "    " if indent else ""
    for call in getattr(message, "tool_calls", []) or []:
        name = call.get("name", "tool") if isinstance(call, dict) else getattr(call, "name", "tool")
        args = (call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {})) or {}
        detail = args.get("query") or args.get("url") or args.get("description") or ""
        if name == "task":
            progress(f"{pad}  ↳ delegating subagent: {str(detail)[:80]}")
        else:
            progress(f"{pad}  → {name}: {str(detail)[:80]}")
        return
    if getattr(message, "type", "") == "tool":
        content = getattr(message, "content", "") or ""
        n = len(content) if isinstance(content, str) else 0
        progress(f"{pad}    ✓ {getattr(message, 'name', 'result')} ({n} chars)")
        return
    if getattr(message, "type", "") == "ai":
        content = getattr(message, "content", "")
        if isinstance(content, str) and content.strip():
            progress(f"{pad}  ✎ {content.strip()[:80]}")


def _file_text(entry) -> str:
    """Normalize a deepagents FileData dict or plain string to a plain string."""
    if isinstance(entry, dict):
        return entry.get("content", "")
    return entry or ""


def _find_report_key(files) -> str | None:
    """Locate the report file. deepagents writes absolute-style keys ('/report.md'),
    so match on basename rather than an exact 'report.md' lookup."""
    for key in ("report.md", "/report.md"):
        if key in files:
            return key
    for key in files:
        if key.rsplit("/", 1)[-1] == "report.md":
            return key
    return None


def _extract_report(out, messages) -> str:
    files = out.get("files") or {}
    key = _find_report_key(files)
    if key is not None:
        return _file_text(files[key])
    for m in reversed(messages):
        content = getattr(m, "content", "")
        if isinstance(content, str) and content.strip():
            return content
    return ""


def _extract_trace(out, messages) -> Trace:
    files = out.get("files") or {}
    tool_calls, queries, sources, subagents = 0, [], [], 0
    for m in messages:
        for call in getattr(m, "tool_calls", []) or []:
            if isinstance(call, dict):
                name = call.get("name", "")
                args = call.get("args", {}) or {}
            else:
                name = getattr(call, "name", "") or ""
                args = getattr(call, "args", {}) or {}
            tool_calls += 1
            if name == "task":
                subagents += 1
            if isinstance(args, dict):
                if name in ("web_search_tool", "web_search") and "query" in args:
                    queries.append(args["query"])
                if name in ("fetch_page_tool", "fetch_page") and "url" in args:
                    sources.append(args["url"])
    return Trace(num_subagents=subagents, tool_calls=tool_calls,
                 queries=queries, sources=sources,
                 files={k: _file_text(v) for k, v in files.items()})
