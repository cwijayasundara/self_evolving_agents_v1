import json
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


def _cache_path(cache_dir: Path, harness: Harness, question_id: str) -> Path:
    d = cache_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{harness.harness_hash()}-{question_id}.json"


def run_research(question_id, question, harness, *, model, tools, cache_dir, runner=None) -> RunResult:
    path = _cache_path(cache_dir, harness, question_id)
    if path.exists():
        raw = json.loads(path.read_text())
        return RunResult(report=raw["report"], trace=Trace(**raw["trace"]))
    runner = runner or deepagents_runner
    result = runner(question, harness, model, tools)
    path.write_text(json.dumps({"report": result.report, "trace": asdict(result.trace)}))
    return result


def deepagents_runner(question, harness, model, tools) -> RunResult:
    from sera.harness.builder import build_research_agent

    agent = build_research_agent(harness, model=model, tools=tools)
    config = {"recursion_limit": harness.runtime_policy["recursion_limit"]}
    out = agent.invoke({"messages": [{"role": "user", "content": question}]}, config=config)
    messages = out.get("messages", [])
    report = _extract_report(out, messages)
    trace = _extract_trace(out, messages)
    return RunResult(report=report, trace=trace)


def _file_text(entry) -> str:
    """Normalize a deepagents FileData dict or plain string to a plain string."""
    if isinstance(entry, dict):
        return entry.get("content", "")
    return entry or ""


def _extract_report(out, messages) -> str:
    files = out.get("files") or {}
    if "report.md" in files:
        return _file_text(files["report.md"])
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
